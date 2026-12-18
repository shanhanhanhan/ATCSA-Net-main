#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ATCSA-Net training: SCP preprocessing + confusion-guided cascade (ACGC).

Stage 0 fits a flat 5-class CNN without CCSTA. Algorithm 1 then builds the
hierarchy from that model's validation confusion (tau_d = 0.12, 0.08, 0.05,
tau_stop = 0.05) and freezes it. Each internal node is trained on the
ground-truth subset only. Binary heads use BCE and, except at the root,
CCSTA. Multi-class heads use cross-entropy. The main recipe does not add
the optional S2 triplet term.

Checkpoints are the weights after the fixed epoch budget, not the
best-validation snapshot.
"""

import json
import random
import re
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

from atcsa_model import ATCSANet, batch_hard_triplet_loss
from hierarchy import (
    TAU_BY_DEPTH,
    TAU_STOP,
    MAX_DEPTH,
    build_hierarchy,
    final_class_node,
    format_tree,
    iter_decision_nodes,
    legacy_paper_tree,
    local_target,
    n_outputs,
    node_key,
    predict_slot,
    route_one,
)

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ---------------------------------------------------------------------------
# Hyper-parameters (paper: Adam, 50 epochs, StepLR, L_c=2)
# ---------------------------------------------------------------------------
BLOCK_WIDTH = 128
BLOCK_HEIGHT = 128
BATCH_SIZE = 32
LEARNING_RATE = 0.001
NUM_EPOCHS = 50
RHO_WARMUP_EPOCHS = 0
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
N_TEST_PER_CLASS = 108
N_VAL_PER_CLASS = 108
CHUNK_SIZE = 2
NUM_HEADS = 8
TRIPLET_WEIGHT = 0.0
TRIPLET_MARGIN = 1.0
TRIPLET_DIM = 128

CATEGORIES = ['人工挖掘', '机械挖掘', '收割机', '旋耕机', '定向钻']
CATEGORIES_EN = [
    'Manual Digging',
    'Mechanical Digging',
    'Harvester',
    'Rotary Tiller',
    'Directional Drill',
]
NUM_CLASSES = len(CATEGORIES)

# Paper hierarchy (must stay identical to the manuscript)
# G0 = {0, 4}, G1 = {2, 3}, G2 = {1}
FINE_S2_CLASSES = (0, 4)  # Manual Digging vs Directional Drill
FINE_S1_CLASSES = (2, 3)  # Harvester vs Rotary Tiller

CHECKPOINT_DIR = Path('./checkpoints')
FIGURE_DIR = Path('./figures')


# ---------------------------------------------------------------------------
# SCP dataset
# ---------------------------------------------------------------------------
def extract_points_from_filename(filename):
    return [int(m) for m in re.findall(r'point_(\d+)', filename)]


def scp_transform(image, point_pos):
    """SCP: 128-wide window centered on the logged event index, then resize time to 128."""
    height, width = image.shape
    if width <= BLOCK_WIDTH:
        start = 0
    else:
        start = int(point_pos) - BLOCK_WIDTH // 2
        start = max(0, min(start, width - BLOCK_WIDTH))
    crop = image[:, start:start + BLOCK_WIDTH]
    if crop.shape[1] < BLOCK_WIDTH:
        pad = np.zeros((height, BLOCK_WIDTH - crop.shape[1]), dtype=crop.dtype)
        crop = np.concatenate([crop, pad], axis=1)

    crop = cv2.resize(crop, (BLOCK_WIDTH, BLOCK_HEIGHT), interpolation=cv2.INTER_LINEAR)
    crop = crop.astype(np.float32)
    if crop.max() > 1.0:
        crop = crop / 255.0
    return crop


class SCPDataset(Dataset):
    """One standardized 128x128 patch per npy file, centered on the logged event index."""

    def __init__(self, samples, label_mapper=None):
        """
        Args:
            samples: list of (path, original_label)
            label_mapper: optional fn(original_label) -> training label
        """
        self.patches = []
        self.original_labels = []
        self.paths = []
        self.label_mapper = label_mapper

        for path, orig_label in tqdm(samples, desc='SCP load', leave=False):
            path = Path(path)
            try:
                image = np.load(path)
                points = extract_points_from_filename(path.name)
                point_pos = points[0] if points else image.shape[1] // 2
                patch = scp_transform(image, point_pos)
            except Exception as exc:
                print(f'  skip {path}: {exc}')
                continue
            self.patches.append(patch)
            self.original_labels.append(orig_label)
            self.paths.append(str(path))
    
    def __len__(self):
        return len(self.patches)
    
    def __getitem__(self, idx):
        patch = torch.from_numpy(self.patches[idx]).unsqueeze(0).float()
        orig = self.original_labels[idx]
        label = self.label_mapper(orig) if self.label_mapper else orig
        return patch, torch.tensor(label, dtype=torch.long)


class LabelView(Dataset):
    """Reuse cached SCP patches with a different label map / class filter."""

    def __init__(self, base, mapper=None, allowed=None):
        self.base = base
        self.mapper = mapper
        self.ids = [
            i for i in range(len(base))
            if allowed is None or base.original_labels[i] in allowed
        ]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        i = self.ids[idx]
        patch = torch.from_numpy(self.base.patches[i]).unsqueeze(0).float()
        orig = self.base.original_labels[i]
        label = self.mapper(orig) if self.mapper else orig
        return patch, torch.tensor(label, dtype=torch.long)

    @property
    def original_labels(self):
        return [self.base.original_labels[i] for i in self.ids]


def collect_file_samples(data_path, categories):
    samples = []
    data_path = Path(data_path)
    print('\nIndexing npy files...')
    for class_idx, category in enumerate(categories):
        files = sorted((data_path / category).glob('*.npy'))
        print(f'  {category}: {len(files)} files')
        for f in files:
            samples.append((str(f), class_idx))
    return samples


def equal_per_class_split(samples, n_per_class=540, n_test=N_TEST_PER_CLASS,
                          n_val=N_VAL_PER_CLASS, seed=SEED):
    """Equal 540/class then 108/108/rest, matching the paper test cardinality."""
    by_class = defaultdict(list)
    for item in samples:
        by_class[item[1]].append(item)

    rng = np.random.RandomState(seed)
    train, val, test = [], [], []
    print('\nPer-class split (cap 540, 108 test / 108 val):')
    for c, name in enumerate(CATEGORIES):
        items = list(by_class[c])
        rng.shuffle(items)
        if len(items) > n_per_class:
            items = items[:n_per_class]
        n = len(items)
        if n >= n_test + n_val + 1:
            n_te, n_va = n_test, n_val
        else:
            n_te = max(1, int(round(n * 0.2)))
            n_va = max(1, int(round(n * 0.2)))
            if n_te + n_va >= n:
                n_te = max(1, n // 5)
                n_va = max(1, n // 5)
        n_tr = n - n_te - n_va
        test.extend(items[:n_te])
        val.extend(items[n_te:n_te + n_va])
        train.extend(items[n_te + n_va:])
        print(f'  {name}: train={n_tr}, val={n_va}, test={n_te} (files {n}/{len(by_class[c])})')
    rng.shuffle(train)
    return train, val, test


def filter_pair(samples, pair):
    return [s for s in samples if s[1] in pair]


# ---------------------------------------------------------------------------
# Metrics / plots
# ---------------------------------------------------------------------------
def confusion_profile(cm):
    """Every Table-2 statistic from one count matrix.

    CS is the off-diagonal count. Normalized CS and the mean per-class
    off-diagonal rate are both percentages. On a balanced test set they are
    the same number, because each is total errors divided by the number of
    samples. Top-k uses directed cells (Manual Digging → Directional Drill is
    one cell). Tail mass is CS minus the top-3 cells, so tail + top-3 = CS.
    """
    cm = np.asarray(cm, dtype=np.float64)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError('confusion matrix must be square')
    n_classes = cm.shape[0]
    n_samples = float(cm.sum())
    cs = float(n_samples - np.trace(cm))
    cells = [
        (float(cm[i, j]), int(i), int(j))
        for i in range(n_classes)
        for j in range(n_classes)
        if i != j
    ]
    cells.sort(key=lambda item: (-item[0], item[1], item[2]))
    top_mass = {}
    for k in (1, 3, 5):
        top_mass[k] = float(sum(value for value, _, _ in cells[:k]))
    row_sum = cm.sum(axis=1)
    rates = [
        (row_sum[i] - cm[i, i]) / row_sum[i]
        for i in range(n_classes)
        if row_sum[i] > 0
    ]
    if cs > 0:
        probs = np.array([value for value, _, _ in cells if value > 0], dtype=np.float64) / cs
        entropy = float(-(probs * np.log(probs)).sum())
    else:
        entropy = 0.0
    tail = cs - top_mass[3]
    profile = {
        'n_samples': int(n_samples),
        'confusion_score': cs,
        'normalized_cs_pct': (100.0 * cs / n_samples) if n_samples else 0.0,
        'mean_offdiag_pct': (100.0 * float(np.mean(rates))) if rates else 0.0,
        'top_mass': {str(k): top_mass[k] for k in top_mass},
        'top_share_pct': {
            str(k): (100.0 * top_mass[k] / cs) if cs else 0.0 for k in top_mass
        },
        'tail_outside_top3': tail,
        'entropy_nats': entropy,
        'top_pairs': [
            {'true': i, 'pred': j, 'count': value}
            for value, i, j in cells[:5]
            if value > 0
        ],
    }
    if abs(profile['top_mass']['3'] + profile['tail_outside_top3'] - cs) > 1e-6:
        raise RuntimeError('Table-2 identity failed: top-3 mass + tail != CS')
    return profile


def compute_metrics(y_true, y_pred, num_classes):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(range(num_classes))
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average='macro', zero_division=0
    )
    kappa = cohen_kappa_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cs = int(cm.sum() - np.trace(cm))
    specificities = []
    for i in range(num_classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - tp - fp - fn
        specificities.append(float(tn / (tn + fp)) if (tn + fp) else 0.0)
    return {
        'accuracy': float(acc),
        'macro_precision': float(precision),
        'macro_recall': float(recall),
        'macro_f1': float(f1),
        'macro_specificity': float(np.mean(specificities)),
        'kappa': float(kappa),
        'confusion_score': cs,
        'confusion_matrix': cm.tolist(),
        'confusion_profile': confusion_profile(cm),
        'n_samples': int(len(y_true)),
    }


def plot_confusion(cm, names, title, save_path):
    plt.figure(figsize=(8, 6.5))
    sns.heatmap(np.asarray(cm), annot=True, fmt='d', cmap='Blues',
                xticklabels=names, yticklabels=names)
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_curves(history, title, save_path):
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title(f'{title} Loss')
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train Acc')
    plt.plot(history['val_acc'], label='Val Acc')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.title(f'{title} Accuracy')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def save_checkpoint(path, model, extra=None):
    payload = {
        'state_dict': model.state_dict(),
        'num_classes': getattr(model, 'num_classes', None),
        'use_ccsta': getattr(model, 'use_ccsta', False),
        'use_metric': getattr(model, 'use_metric', False),
        'metric_dim': getattr(model, 'metric_dim', TRIPLET_DIM),
    }
    if extra:
        payload.update(extra)
    if 'chunk_size' not in payload and getattr(model, 'ccsta', None) is not None:
        payload['chunk_size'] = model.ccsta.chunk_size
    torch.save(payload, path)


def load_atcsa(path, num_classes, use_ccsta=True, chunk_size=None):
    try:
        ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=DEVICE)
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        num_classes = ckpt.get('num_classes', num_classes)
        use_ccsta = ckpt.get('use_ccsta', use_ccsta)
        if chunk_size is None:
            chunk_size = ckpt.get('chunk_size', CHUNK_SIZE)
        state = ckpt['state_dict']
        use_metric = bool(ckpt.get('use_metric', False))
        metric_dim = int(ckpt.get('metric_dim', TRIPLET_DIM))
    else:
        state = ckpt
        if chunk_size is None:
            chunk_size = CHUNK_SIZE
        use_metric = False
        metric_dim = TRIPLET_DIM
    weight = state.get('metric_head.weight') if isinstance(state, dict) else None
    if weight is not None:
        use_metric = True
        metric_dim = int(weight.shape[0])
    model = ATCSANet(
        num_classes=num_classes, use_ccsta=use_ccsta, num_heads=NUM_HEADS,
        chunk_size=chunk_size, use_metric=use_metric, metric_dim=metric_dim,
    ).to(DEVICE)
    model.load_state_dict(state)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Train / eval loops
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_eval(model, loader, binary=False):
    model.eval()
    total_loss = 0.0
    preds, labels = [], []
    criterion = nn.BCEWithLogitsLoss() if binary else nn.CrossEntropyLoss()
    for images, targets in loader:
        images = images.to(DEVICE)
        targets = targets.to(DEVICE)
        logits = model(images)
        if binary:
            logits = logits.view(-1)
            loss = criterion(logits, targets.float())
            pred = (logits > 0).long()
        else:
            loss = criterion(logits, targets)
            pred = logits.argmax(dim=1)
        total_loss += loss.item() * images.size(0)
        preds.extend(pred.cpu().numpy().tolist())
        labels.extend(targets.cpu().numpy().tolist())
    n = max(len(labels), 1)
    acc = 100.0 * accuracy_score(labels, preds)
    return total_loss / n, acc, preds, labels


def train_one_model(model, train_loader, val_loader, num_epochs, save_path,
                    title, binary=False, use_triplet=False):
    if binary:
        criterion = nn.BCEWithLogitsLoss()
    else:
        criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    last_val_preds, last_val_labels = [], []
    last_val_acc = -1.0

    print(f'\nTraining {title} on {DEVICE} ...')
    print('=' * 80)
    for epoch in range(num_epochs):
        model.train()
        if RHO_WARMUP_EPOCHS > 0:
            model.set_rho_trainable(epoch >= RHO_WARMUP_EPOCHS)

        running_loss = 0.0
        n_seen = 0
        correct = 0
        pbar = tqdm(train_loader, desc=f'{title} {epoch + 1}/{num_epochs}', leave=False)
        for images, targets in pbar:
            images = images.to(DEVICE)
            targets = targets.to(DEVICE)
            optimizer.zero_grad()

            if use_triplet:
                logits, metric_feat = model(images, return_features=True)
            else:
                logits = model(images)

            if binary:
                logits = logits.view(-1)
                loss = criterion(logits, targets.float())
                pred = (logits > 0).long()
            else:
                loss = criterion(logits, targets)
                pred = logits.argmax(dim=1)

            if use_triplet:
                loss = loss + TRIPLET_WEIGHT * batch_hard_triplet_loss(
                    metric_feat, targets, margin=TRIPLET_MARGIN
                )

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            bs = images.size(0)
            running_loss += loss.item() * bs
            n_seen += bs
            correct += (pred == targets).sum().item()
            pbar.set_postfix(loss=f'{loss.item():.4f}',
                             acc=f'{100.0 * correct / n_seen:.2f}%')

        train_loss = running_loss / max(n_seen, 1)
        train_acc = 100.0 * correct / max(n_seen, 1)
        val_loss, val_acc, val_preds, val_labels = run_eval(
            model, val_loader, binary=binary
        )
        scheduler.step()

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        last_val_preds, last_val_labels = val_preds, val_labels
        last_val_acc = val_acc

        print(f'Epoch {epoch + 1}/{num_epochs}: '
              f'train {train_loss:.4f}/{train_acc:.2f}%  '
              f'val {val_loss:.4f}/{val_acc:.2f}%')

    save_checkpoint(save_path, model, extra={'epoch': num_epochs, 'val_acc': last_val_acc})
    print(f'  [OK] saved {save_path} (epoch {num_epochs}, val acc {last_val_acc:.2f}%)')
    print(f'{title} done. final val acc = {last_val_acc:.2f}%')
    return history, last_val_preds, last_val_labels, last_val_acc


def make_loader(dataset, shuffle):
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle,
                      num_workers=0, pin_memory=torch.cuda.is_available())


def make_balanced_loader(dataset):
    labels = dataset.original_labels
    counts = np.bincount(np.asarray(labels), minlength=5).astype(np.float64)
    weights = 1.0 / np.maximum(counts, 1.0)
    sample_w = [float(weights[int(y)]) for y in labels]
    sampler = WeightedRandomSampler(sample_w, num_samples=len(sample_w), replacement=True)
    return DataLoader(dataset, batch_size=BATCH_SIZE, sampler=sampler,
                      num_workers=0, pin_memory=torch.cuda.is_available())


def new_model(num_classes, use_ccsta=True, chunk_size=None, use_metric=False):
    chunk_size = CHUNK_SIZE if chunk_size is None else chunk_size
    model = ATCSANet(
        num_classes=num_classes, use_ccsta=use_ccsta, num_heads=NUM_HEADS,
        chunk_size=chunk_size, use_metric=use_metric, metric_dim=TRIPLET_DIM,
    ).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'  params = {n_params:,}  ccsta={use_ccsta}  classes={num_classes}  Lc={chunk_size}')
    return model


# ---------------------------------------------------------------------------
# Cascade inference
# ---------------------------------------------------------------------------
def _alias_path(node, is_root):
    members = [int(m) for m in node['members']]
    if is_root:
        return CHECKPOINT_DIR / 'atcsa_coarse.pth'
    if members == [0, 4]:
        return CHECKPOINT_DIR / 'atcsa_fine_s2.pth'
    if members == [2, 3]:
        return CHECKPOINT_DIR / 'atcsa_fine_s1.pth'
    return None


class CascadeEnsemble(nn.Module):
    """Independently trained node classifiers on a frozen confusion tree."""

    def __init__(self, tree, nodes):
        super().__init__()
        self.tree = tree
        self.nodes = nn.ModuleDict(nodes)
        root_key = node_key(tree['members'])
        self.coarse = self.nodes[root_key]
        s1_key = node_key(FINE_S1_CLASSES)
        s2_key = node_key(FINE_S2_CLASSES)
        self.s1 = self.nodes[s1_key] if s1_key in self.nodes else None
        self.s2 = self.nodes[s2_key] if s2_key in self.nodes else None
        self.use_ccsta = any(module.use_ccsta for module in self.nodes.values())

    def forward_heads(self, x):
        out = {}
        for key, module in self.nodes.items():
            logits = module(x)
            out[key] = logits.view(logits.size(0), -1)
        out['coarse'] = out[node_key(self.tree['members'])]
        if self.s1 is not None:
            out['s1'] = out[node_key(FINE_S1_CLASSES)].view(-1)
        if self.s2 is not None:
            out['s2'] = out[node_key(FINE_S2_CLASSES)].view(-1)
        return out


def load_cascade(path=None):
    hpath = CHECKPOINT_DIR / 'hierarchy.json'
    if hpath.exists():
        tree = json.loads(hpath.read_text(encoding='utf-8'))
    else:
        tree = legacy_paper_tree()
    nodes = {}
    for node, is_root in iter_decision_nodes(tree):
        key = node_key(node['members'])
        ckpt = CHECKPOINT_DIR / f'atcsa_{key}.pth'
        if not ckpt.exists():
            alias = _alias_path(node, is_root)
            if alias is None or not alias.exists():
                raise FileNotFoundError(
                    f'Missing checkpoint for node {list(node["members"])}: {ckpt}'
                )
            ckpt = alias
        n_out = n_outputs(node)
        binary = n_out == 2
        use_ccsta = (not is_root) and binary
        nodes[key] = load_atcsa(
            ckpt, num_classes=1 if binary else n_out, use_ccsta=use_ccsta,
        )
    model = CascadeEnsemble(tree, nodes).to(DEVICE)
    model.eval()
    return model


def _binary_nodes(tree):
    nodes = []
    for node, _is_root in iter_decision_nodes(tree):
        if n_outputs(node) == 2 and final_class_node(node):
            nodes.append(node)
    return nodes


@torch.no_grad()
def _collect_routes(model, loader, oracle):
    model.eval()
    y_true, y_pred = [], []
    coarse_true, coarse_pred = [], []
    branches = {
        node_key(node['members']): {
            'members': [int(m) for m in node['members']],
            'y_true': [],
            'y_pred': [],
        }
        for node in _binary_nodes(model.tree)
    }
    root = model.tree
    root_key = node_key(root['members'])

    for images, orig_labels in loader:
        images = images.to(DEVICE)
        logits = {
            key: value.detach().cpu().numpy()
            for key, value in model.forward_heads(images).items()
        }
        labels = orig_labels.cpu().numpy()
        for i, gt in enumerate(labels):
            gt = int(gt)
            pred = route_one(root, lambda key, i=i: logits[key][i], gt, oracle=oracle)
            y_true.append(gt)
            y_pred.append(int(pred))
            if root['children']:
                coarse_true.append(local_target(root, gt))
                coarse_pred.append(predict_slot(logits[root_key][i], len(root['children'])))
            for node in _binary_nodes(root):
                if gt not in node['members']:
                    continue
                key = node_key(node['members'])
                branches[key]['y_true'].append(local_target(node, gt))
                branches[key]['y_pred'].append(
                    predict_slot(logits[key][i], n_outputs(node))
                )
    return {
        'y_true': y_true,
        'y_pred': y_pred,
        'coarse_true': coarse_true,
        'coarse_pred': coarse_pred,
        'n_coarse': len(root['children']),
        'branches': branches,
    }


@torch.no_grad()
def cascade_predict(model, loader):
    """Deployed inference: every branch is the predicted child."""
    return _collect_routes(model, loader, oracle=False)


@torch.no_grad()
def oracle_ingroup_predict(model, loader):
    """In-group evaluation: the true superclass selects the expert."""
    return _collect_routes(model, loader, oracle=True)


@torch.no_grad()
def oracle_branch_accuracy(model, loader, pair, head=None):
    """Fine-head accuracy on ground-truth members of a pair."""
    pack = oracle_ingroup_predict(model, loader)['branches'].get(node_key(sorted(int(c) for c in pair)))
    if not pack or not pack['y_true']:
        return 0.0, [], []
    return 100.0 * accuracy_score(pack['y_true'], pack['y_pred']), pack['y_pred'], pack['y_true']


@torch.no_grad()
def eval_cascade_split(model, loader):
    out = cascade_predict(model, loader)
    if out['coarse_true']:
        coarse_acc = 100.0 * accuracy_score(out['coarse_true'], out['coarse_pred'])
    else:
        coarse_acc = float('nan')
    final_acc = 100.0 * accuracy_score(out['y_true'], out['y_pred'])
    return coarse_acc, final_acc, out


def train_hierarchy(tree, train_5, val_5, num_epochs):
    """Train one frozen-tree node classifier per decision node."""
    import shutil

    for node, is_root in iter_decision_nodes(tree):
        members = [int(m) for m in node['members']]
        n_out = n_outputs(node)
        binary = n_out == 2
        use_ccsta = (not is_root) and binary
        use_metric = TRIPLET_WEIGHT > 0 and set(members) == {0, 4}
        allowed = set(members)

        def mapper(label, node=node):
            return local_target(node, int(label))

        train_ds = LabelView(train_5, mapper=mapper, allowed=allowed)
        val_ds = LabelView(val_5, mapper=mapper, allowed=allowed)
        loss_name = 'BCE' if binary else 'CE'
        attn = 'CNN+CCSTA' if use_ccsta else 'CNN'
        title = f'Node {members} {attn} {loss_name}'
        print('\n' + '#' * 80)
        print(f'{title}  train={len(train_ds)}  val={len(val_ds)}')
        print('#' * 80)
        model = new_model(
            1 if binary else n_out, use_ccsta=use_ccsta, use_metric=use_metric,
        )
        path = CHECKPOINT_DIR / f'atcsa_{node_key(members)}.pth'
        train_one_model(
            model, make_loader(train_ds, True), make_loader(val_ds, False),
            num_epochs, path, title=title, binary=binary, use_triplet=use_metric,
        )
        alias = _alias_path(node, is_root)
        if alias is not None and alias != path:
            shutil.copyfile(path, alias)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description='Train ATCSA-Net cascade or external baselines')
    parser.add_argument('--data', type=str, default='./data')
    parser.add_argument('--epochs', type=int, default=NUM_EPOCHS)
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    parser.add_argument('--lr', type=float, default=LEARNING_RATE)
    parser.add_argument(
        '--model', type=str, default='atcsa',
        choices=['atcsa', 'timesformer', 'mamba'],
        help='atcsa = cascade; timesformer / mamba = flat 5-class SCP baselines',
    )
    parser.add_argument(
        '--ucr', type=str, default='',
        choices=['', 'FordA', 'Wafer', 'ElectricDevices'],
        help='If set, run the official-split UCR protocol instead of DAS',
    )
    parser.add_argument(
        '--triplet-weight', type=float, default=TRIPLET_WEIGHT,
        help='Optional S2 triplet weight. Main result uses 0; Table 14 uses 0.1.',
    )
    return parser.parse_args()


def train_das_baseline(model_name, train_loader, val_loader, test_loader, num_epochs):
    """Flat 5-class TimeSformer / Mamba-1D on the same SCP split as ATCSA."""
    from baseline_models import build_das_baseline, count_params

    print('\n' + '#' * 80)
    print(f'External DAS baseline: {model_name} (flat 5-class, same SCP split)')
    print('#' * 80)
    model = build_das_baseline(model_name, num_classes=5).to(DEVICE)
    print(f'  params = {count_params(model):,}')
    save_path = CHECKPOINT_DIR / f'{model_name}_flat.pth'
    hist, _, _, best = train_one_model(
        model, train_loader, val_loader, num_epochs, save_path,
        title=f'{model_name}-5way', binary=False,
    )
    plot_curves(hist, model_name, FIGURE_DIR / f'{model_name}_curves.png')

    ckpt = torch.load(save_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    _, test_acc, pred, lab = run_eval(model, test_loader, binary=False)
    metrics = compute_metrics(lab, pred, 5)
    print(classification_report(lab, pred, target_names=CATEGORIES, digits=4))
    print(f'{model_name} test ACC={metrics["accuracy"]*100:.2f}%  '
          f'F1={metrics["macro_f1"]:.4f}  CS={metrics["confusion_score"]}')
    out = {
        'model': model_name,
        'params': count_params(model),
        'final_val_acc': best,
        'test': metrics,
    }
    out_path = Path(f'{model_name}_results.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f'Saved {out_path} / {save_path}')
    return out


def main():
    args = parse_args()
    global BATCH_SIZE, LEARNING_RATE, TRIPLET_WEIGHT
    BATCH_SIZE = args.batch_size
    LEARNING_RATE = args.lr
    TRIPLET_WEIGHT = args.triplet_weight
    num_epochs = args.epochs
    data_path = args.data

    if args.ucr:
        from train_ucr import run_ucr
        run_ucr(args.ucr, epochs=num_epochs, batch_size=BATCH_SIZE, lr=LEARNING_RATE)
        return

    CHECKPOINT_DIR.mkdir(exist_ok=True)
    FIGURE_DIR.mkdir(exist_ok=True)

    print(f'Device: {DEVICE}')
    print(f'Hierarchy thresholds tau_d={TAU_BY_DEPTH}, tau_stop={TAU_STOP}, D_max={MAX_DEPTH}')
    print(f'Triplet weight={TRIPLET_WEIGHT} (main result is 0; margin={TRIPLET_MARGIN}, dim={TRIPLET_DIM})')

    split_file = Path('./atcsa_splits.json')
    if split_file.exists() and args.model in ('timesformer', 'mamba'):
        payload = json.loads(split_file.read_text(encoding='utf-8'))
        train_s = [(item['path'], item['label']) for item in payload['train']]
        val_s = [(item['path'], item['label']) for item in payload['val']]
        test_s = [(item['path'], item['label']) for item in payload['test']]
        print(f'Reusing {split_file} (train={len(train_s)} val={len(val_s)} test={len(test_s)})')
    else:
        all_samples = collect_file_samples(data_path, CATEGORIES)
        train_s, val_s, test_s = equal_per_class_split(all_samples)
        split_payload = {
            'train': [{'path': p, 'label': int(l)} for p, l in train_s],
            'val': [{'path': p, 'label': int(l)} for p, l in val_s],
            'test': [{'path': p, 'label': int(l)} for p, l in test_s],
            'categories': CATEGORIES,
        }
        with open(split_file, 'w', encoding='utf-8') as f:
            json.dump(split_payload, f, ensure_ascii=False, indent=2)
        print('Saved atcsa_splits.json')

    # Shared 5-class tensors (SCP once).
    print('\nBuilding SCP datasets (5-class labels)...')
    train_5 = SCPDataset(train_s)
    val_5 = SCPDataset(val_s)
    test_5 = SCPDataset(test_s)
    train_5_loader = make_loader(train_5, True)
    val_5_loader = make_loader(val_5, False)
    test_5_loader = make_loader(test_5, False)
    print(f'  train={len(train_5)}  val={len(val_5)}  test={len(test_5)}')

    if args.model in ('timesformer', 'mamba'):
        train_das_baseline(
            args.model, train_5_loader, val_5_loader, test_5_loader, num_epochs,
        )
        return

    results = {}

    # ----- Stage 0: flat pre-training (confusion source) -----
    print('\n' + '#' * 80)
    print('Stage 0: 5-class pre-training (flat baseline / confusion matrix)')
    print('#' * 80)
    pre_path = CHECKPOINT_DIR / 'atcsa_pretrain.pth'
    pre_model = new_model(num_classes=5, use_ccsta=False)
    hist, _, _, best = train_one_model(
        pre_model, train_5_loader, val_5_loader, num_epochs, pre_path,
        title='Pretrain-5way', binary=False
    )
    plot_curves(hist, 'Pretrain', FIGURE_DIR / 'pretrain_curves.png')
    pre_model = load_atcsa(pre_path, num_classes=5)
    _, pre_val_acc, pre_val_pred, pre_val_lab = run_eval(pre_model, val_5_loader)
    _, pre_test_acc, pre_test_pred, pre_test_lab = run_eval(pre_model, test_5_loader)
    pre_val_m = compute_metrics(pre_val_lab, pre_val_pred, 5)
    pre_test_m = compute_metrics(pre_test_lab, pre_test_pred, 5)
    plot_confusion(pre_val_m['confusion_matrix'], CATEGORIES_EN,
                   'Pretrain Validation Confusion', FIGURE_DIR / 'pretrain_val_confusion.png')
    plot_confusion(pre_test_m['confusion_matrix'], CATEGORIES_EN,
                   'Pretrain Test Confusion (flat)', FIGURE_DIR / 'pretrain_test_confusion.png')
    print('\nPretrain val confusion (rows=true):')
    print(np.array(pre_val_m['confusion_matrix']))
    print(f'Flat test ACC={pre_test_m["accuracy"] * 100:.2f}%  CS={pre_test_m["confusion_score"]}')
    tree = build_hierarchy(
        np.array(pre_val_m['confusion_matrix']),
        tau_by_depth=TAU_BY_DEPTH, tau_stop=TAU_STOP, max_depth=MAX_DEPTH,
    )
    print('Induced hierarchy:')
    print(format_tree(tree))
    hierarchy_path = CHECKPOINT_DIR / 'hierarchy.json'
    hierarchy_path.write_text(json.dumps(tree, indent=2), encoding='utf-8')
    print(f'Saved {hierarchy_path}')
    results['pretrain'] = {
        'final_val_acc': best,
        'val': pre_val_m,
        'test': pre_test_m,
    }
    results['hierarchy'] = tree

    train_hierarchy(tree, train_5, val_5, num_epochs)

    print('\n' + '#' * 80)
    print('Deployed cascade on the held-out test set')
    print('#' * 80)
    cascade_model = load_cascade()
    routed = cascade_predict(cascade_model, test_5_loader)
    routed_m = compute_metrics(routed['y_true'], routed['y_pred'], 5)
    out = oracle_ingroup_predict(cascade_model, test_5_loader)
    ingroup_m = compute_metrics(out['y_true'], out['y_pred'], 5)

    coarse_m = None
    if routed['n_coarse']:
        coarse_names = [str(child['members']) for child in cascade_model.tree['children']]
        coarse_m = compute_metrics(
            routed['coarse_true'], routed['coarse_pred'], routed['n_coarse'],
        )
        plot_confusion(coarse_m['confusion_matrix'], coarse_names,
                       'Coarse Test Confusion', FIGURE_DIR / 'coarse_test_confusion.png')
    plot_confusion(routed_m['confusion_matrix'], CATEGORIES_EN,
                   'Predicted Routing (5-class)',
                   FIGURE_DIR / 'cascade_test_confusion.png')
    plot_confusion(routed_m['confusion_matrix'], CATEGORIES_EN,
                   'Confusion Matrix', 'confusion_matrix.png')

    def branch_report(pack_map):
        summary = {}
        for key, pack in pack_map.items():
            if not pack['y_true']:
                continue
            metrics = compute_metrics(pack['y_true'], pack['y_pred'], 2)
            metrics['members'] = pack['members']
            summary[key] = metrics
        return summary

    branch_m = branch_report(out['branches'])

    print('\nClassification report (deployed cascade, predicted routing):')
    print(classification_report(routed['y_true'], routed['y_pred'],
                                target_names=CATEGORIES, digits=4))

    print('\n' + '=' * 80)
    print('Deployed system')
    print('=' * 80)
    if coarse_m is not None:
        print(f'  Coarse ACC: {coarse_m["accuracy"] * 100:.2f}%')
    print(f'  5-class ACC (predicted routing): {routed_m["accuracy"] * 100:.2f}%')
    print(f'  Macro-F1: {routed_m["macro_f1"]:.4f}')
    print(f'  Kappa: {routed_m["kappa"]:.4f}')
    print(f'  CS: {routed_m["confusion_score"]}  (flat CS={pre_test_m["confusion_score"]})')
    print('  --- diagnostic: oracle in-group (true superclass, not deployed) ---')
    for key, metrics in branch_m.items():
        print(f'  branch {metrics["members"]} in-group ACC: {metrics["accuracy"] * 100:.2f}%')
    print(f'  5-class ACC (in-group): {ingroup_m["accuracy"] * 100:.2f}%')
    print('=' * 80)

    results['coarse_test'] = coarse_m
    results['branches_ingroup'] = branch_m
    results['ingroup_test'] = ingroup_m
    results['cascade_test'] = routed_m
    results['predicted_routing'] = routed_m
    results['predicted_routing_acc'] = routed_m['accuracy']
    results['predictions'] = {
        'y_true': routed['y_true'],
        'y_pred': routed['y_pred'],
    }
    with open('atcsa_results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print('\nSaved atcsa_results.json, checkpoints/, figures/')
    print('Training complete.')


if __name__ == '__main__':
    main()
