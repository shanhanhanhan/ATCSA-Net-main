#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""UCR official-split check for ACGC (FordA, Wafer, ElectricDevices).

Flat models train on the full official TRAIN split and are tested on official TEST.
ACGC estimates confusion on a stratified 20% holdout of TRAIN, then trains node
classifiers only on the remaining fit split. Binary sets keep the flat head.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix
from torch.utils.data import DataLoader, Dataset

from baseline_models import ATCSA1D, build_ucr_model, count_params
from hierarchy import build_hierarchy, format_tree, iter_decision_nodes, local_target, n_outputs, node_key, route_one
from train_classification_model import (
    DEVICE,
    LEARNING_RATE,
    SEED,
    compute_metrics,
    save_checkpoint,
)


UCR_DIR = Path('./ucr_data')
UCR_URLS = [
    'https://www.timeseriesclassification.com/Downloads/{name}.zip',
    'https://www.timeseriesclassification.com/aeon-toolkit/{name}.zip',
    'https://timeseriesclassification.com/Downloads/{name}.zip',
]


def _http_get(url):
    req = Request(url, headers={'User-Agent': 'Mozilla/5.0 (research; ATCSA-Net UCR fetch)'})
    with urlopen(req, timeout=180) as resp:
        return resp.read()
UCR_DATASETS = {
    'FordA': {'expected_len': 500},
    'Wafer': {'expected_len': 152},
    'ElectricDevices': {'expected_len': 96},
}


class SeriesSet(Dataset):
    def __init__(self, x, y):
        self.x = torch.from_numpy(x).float().unsqueeze(1)
        self.y = torch.from_numpy(y).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def parse_ts(text):
    rows, labels = [], []
    data = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.lower().startswith('@data'):
            data = True
            continue
        if not data or line.startswith('@'):
            continue
        if ':' in line:
            body, lab = line.rsplit(':', 1)
            vals = [float(v) for v in body.split(',') if v not in ('', '?')]
            labels.append(lab.strip())
        else:
            parts = [p.strip() for p in line.split(',') if p.strip() != '']
            vals = [float(v) for v in parts[:-1]]
            labels.append(parts[-1])
        rows.append(vals)
    uniq = sorted(set(labels), key=lambda s: (s[0] not in '-0123456789', s))
    mapping = {lab: i for i, lab in enumerate(uniq)}
    y = np.array([mapping[l] for l in labels], dtype=np.int64)
    width = max(len(r) for r in rows)
    x = np.zeros((len(rows), width), dtype=np.float32)
    for i, r in enumerate(rows):
        x[i, :len(r)] = np.asarray(r, dtype=np.float32)
    return x, y, len(uniq)


def _extract_pair(dest, name):
    for suffix in ('.ts', '.tsv', '.txt'):
        train = list(dest.rglob(f'{name}_TRAIN{suffix}'))
        test = list(dest.rglob(f'{name}_TEST{suffix}'))
        if train and test:
            return train[0], test[0]
    return None, None


def download_ucr(name):
    dest = UCR_DIR / name
    dest.mkdir(parents=True, exist_ok=True)
    train, test = _extract_pair(dest, name)
    if train and test:
        return train, test

    tsv_mirrors = [
        f'https://raw.githubusercontent.com/hfawaz/cd-diagram/master/{name}/{name}_{{split}}.tsv',
    ]
    got = True
    for split in ('TRAIN', 'TEST'):
        local = dest / f'{name}_{split}.tsv'
        if local.exists():
            continue
        ok = False
        for tmpl in tsv_mirrors:
            url = tmpl.format(split=split)
            print(f'Downloading {url} ...')
            try:
                local.write_bytes(_http_get(url))
                ok = True
                break
            except Exception as exc:
                print(f'  failed: {exc}')
        got = got and ok
    train, test = _extract_pair(dest, name)
    if train and test:
        return train, test

    archive = UCR_DIR / 'UCRArchive2018.zip'
    if not archive.exists():
        zurl = 'https://zenodo.org/records/11198697/files/UCR%20Archive%202018.zip?download=1'
        print(f'Downloading {zurl} (full UCR 2018, ~300MB) ...')
        archive.write_bytes(_http_get(zurl))
    print(f'Extracting {name} from {archive} ...')
    with zipfile.ZipFile(archive) as zf:
        members = [m for m in zf.namelist() if f'/{name}/' in m.replace('\\', '/') or m.rstrip('/').endswith(f'/{name}')]
        if not members:
            members = [m for m in zf.namelist() if name in m]
        for m in members:
            zf.extract(m, dest)
    train, test = _extract_pair(dest, name)
    if not train:
        raise FileNotFoundError(f'no TRAIN file for {name} after all mirrors')
    return train, test


def parse_tsv(text):
    """UCR 2018 TSV: first column is the label, remaining columns are the series."""
    rows, labels = [], []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.replace(',', '\t').split()
        if len(parts) < 2:
            parts = line.split(',')
        labels.append(parts[0])
        rows.append([float(v) for v in parts[1:]])
    uniq = sorted(set(labels), key=lambda s: (s[0] not in '-0123456789', float(s) if s.replace('-', '', 1).replace('.', '', 1).isdigit() else s))
    mapping = {lab: i for i, lab in enumerate(uniq)}
    y = np.array([mapping[l] for l in labels], dtype=np.int64)
    width = max(len(r) for r in rows)
    x = np.zeros((len(rows), width), dtype=np.float32)
    for i, r in enumerate(rows):
        x[i, :len(r)] = np.asarray(r, dtype=np.float32)
    return x, y, len(uniq)


def load_table(path):
    text = Path(path).read_text(encoding='utf-8', errors='ignore')
    if path.suffix.lower() == '.ts' or '@data' in text.lower():
        return parse_ts(text)
    return parse_tsv(text)


def load_ucr(name):
    train_ts, test_ts = download_ucr(name)
    x_tr, y_tr, k1 = load_table(train_ts)
    x_te, y_te, k2 = load_table(test_ts)
    # z-norm per series
    def znorm(x):
        mu = x.mean(axis=1, keepdims=True)
        sd = x.std(axis=1, keepdims=True)
        sd[sd < 1e-6] = 1.0
        return (x - mu) / sd
    return znorm(x_tr), y_tr, znorm(x_te), y_te, max(k1, k2)


def make_loader(ds, shuffle, batch_size):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def train_flat(model, train_loader, val_loader, epochs, save_path, title, binary=False):
    """Fixed epoch budget. The saved weights are the last epoch."""
    model = model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=20, gamma=0.5)
    criterion = nn.BCEWithLogitsLoss() if binary else nn.CrossEntropyLoss()
    for epoch in range(epochs):
        model.train()
        correct = n = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            logits = model(xb)
            if binary:
                logits = logits.view(-1)
                loss = criterion(logits, yb.float())
                hit = ((logits > 0).long() == yb).sum().item()
            else:
                loss = criterion(logits, yb)
                hit = (logits.argmax(1) == yb).sum().item()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            correct += hit
            n += yb.size(0)
        sched.step()
        message = f'  {title} {epoch+1}/{epochs} train {100 * correct / max(n, 1):.2f}%'
        if val_loader is not None:
            val_acc, _, _ = eval_acc(model, val_loader, binary=binary)
            message += f'  val {val_acc:.2f}%'
        print(message)
    save_checkpoint(save_path, model, extra={'epoch': epochs})
    return model


@torch.no_grad()
def eval_acc(model, loader, binary=False):
    model.eval()
    preds, labels = [], []
    for xb, yb in loader:
        xb = xb.to(DEVICE)
        logits = model(xb)
        if binary:
            pred = (logits.view(-1) > 0).long().cpu().numpy()
        else:
            pred = logits.argmax(1).cpu().numpy()
        preds.extend(pred.tolist())
        labels.extend(yb.numpy().tolist())
    acc = 100.0 * accuracy_score(labels, preds)
    return acc, preds, labels


def stratified_holdout(labels, val_ratio=0.2, seed=SEED):
    """Hold out a stratified slice of official TRAIN for confusion estimation only."""
    rng = np.random.RandomState(seed)
    fit_idx, val_idx = [], []
    for cls in np.unique(labels):
        idx = np.where(labels == cls)[0]
        rng.shuffle(idx)
        if len(idx) < 2:
            fit_idx.extend(idx.tolist())
            continue
        n_val = int(round(len(idx) * val_ratio))
        n_val = min(max(1, n_val), len(idx) - 1)
        val_idx.extend(idx[:n_val].tolist())
        fit_idx.extend(idx[n_val:].tolist())
    return np.asarray(fit_idx, dtype=np.int64), np.asarray(val_idx, dtype=np.int64)


def _node_split(x, y, indices, node):
    members = set(int(m) for m in node['members'])
    xs, ys = [], []
    for i in indices:
        label = int(y[i])
        if label in members:
            xs.append(x[i])
            ys.append(local_target(node, label))
    if not xs:
        return None
    return np.stack(xs), np.asarray(ys, dtype=np.int64)


@torch.no_grad()
def predict_tree(models, tree, loader):
    y_true, y_pred = [], []
    for xb, yb in loader:
        xb = xb.to(DEVICE)
        cached = {
            key: module(xb).detach().cpu().numpy()
            for key, module in models.items()
        }
        for i, gt in enumerate(yb.numpy().tolist()):
            pred = route_one(tree, lambda key, i=i: cached[key][i], int(gt), oracle=False)
            y_true.append(int(gt))
            y_pred.append(int(pred))
    return y_true, y_pred


def run_ucr(name, epochs=50, batch_size=32, lr=None):
    if name not in UCR_DATASETS:
        raise ValueError(f'unsupported UCR set {name}, choose {list(UCR_DATASETS)}')
    if lr is not None:
        global LEARNING_RATE
        LEARNING_RATE = lr

    print('=' * 80)
    print(f'UCR {name} on {DEVICE}')
    print('=' * 80)
    x_tr, y_tr, x_te, y_te, n_cls = load_ucr(name)
    in_len = x_tr.shape[1]
    print(f'  train={len(y_tr)} test={len(y_te)} len={in_len} classes={n_cls}')

    # Table 12 uses the official TRAIN/TEST split. Flat models see all of TRAIN.
    test_ds = SeriesSet(x_te, y_te)
    train_loader = make_loader(SeriesSet(x_tr, y_tr), True, batch_size)
    test_loader = make_loader(test_ds, False, batch_size)

    ckpt_dir = Path('./checkpoints') / 'ucr' / name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results = {'dataset': name, 'n_classes': n_cls, 'length': in_len, 'device': str(DEVICE)}

    for key in ('cnn', 'trans', 'atcsa'):
        print(f'\n--- {name} / {key} ---')
        model = build_ucr_model(key, n_cls, in_len)
        print(f'  params={count_params(model):,}')
        path = ckpt_dir / f'{key}.pth'
        train_flat(model, train_loader, None, epochs, path, f'{name}-{key}')
        acc, pred, lab = eval_acc(model, test_loader)
        m = compute_metrics(lab, pred, n_cls)
        results[key] = {
            'test_acc': acc,
            'macro_f1': m['macro_f1'],
            'params': count_params(model),
            'confusion_score': m['confusion_score'],
        }
        print(f'  TEST ACC={acc:.2f}%  F1={m["macro_f1"]:.4f}')

    print(f'\n--- {name} / ATCSA+ACGC ---')
    if n_cls <= 2:
        results['atcsa_acgc'] = {
            **results['atcsa'],
            'note': 'Binary confusion graph is a single component, so ACGC equals the flat ATCSA-1D head.',
        }
        print('  ACGC == flat ATCSA (K<=2)')
    else:
        fit_idx, val_idx = stratified_holdout(y_tr, 0.2, SEED)
        print(f'  confusion split: fit={len(fit_idx)} val={len(val_idx)} (val is not a cascade-training target)')
        ref = build_ucr_model('atcsa', n_cls, in_len)
        ref_path = ckpt_dir / 'atcsa_ref.pth'
        train_flat(
            ref,
            make_loader(SeriesSet(x_tr[fit_idx], y_tr[fit_idx]), True, batch_size),
            None, epochs, ref_path, f'{name}-ref',
        )
        _, val_pred, val_lab = eval_acc(
            ref, make_loader(SeriesSet(x_tr[val_idx], y_tr[val_idx]), False, batch_size),
        )
        cm = confusion_matrix(val_lab, val_pred, labels=list(range(n_cls)))
        tree = build_hierarchy(cm)
        print('  induced hierarchy:')
        print(format_tree(tree))
        (ckpt_dir / 'hierarchy.json').write_text(json.dumps(tree, indent=2), encoding='utf-8')
        if not tree['children']:
            results['atcsa_acgc'] = {
                **results['atcsa'],
                'hierarchy': tree,
                'note': 'Algorithm 1 returned a single leaf, so ACGC equals the flat head.',
            }
            print('  ACGC == flat ATCSA (no split)')
        else:
            models = {}
            for node, _is_root in iter_decision_nodes(tree):
                packed = _node_split(x_tr, y_tr, fit_idx, node)
                n_out = n_outputs(node)
                binary = n_out == 2
                key = node_key(node['members'])
                expert = ATCSA1D(1 if binary else n_out, in_len).to(DEVICE)
                e_path = ckpt_dir / f'acgc_{key}.pth'
                if packed is None:
                    raise RuntimeError(f'no fit samples for node {node["members"]}')
                xs, ys = packed
                train_flat(
                    expert,
                    make_loader(SeriesSet(xs, ys), True, batch_size),
                    None, epochs, e_path, f'{name}-{key}',
                    binary=binary,
                )
                models[key] = expert
            yt, yp = predict_tree(models, tree, test_loader)
            m = compute_metrics(yt, yp, n_cls)
            results['atcsa_acgc'] = {
                'test_acc': m['accuracy'] * 100.0,
                'macro_f1': m['macro_f1'],
                'confusion_score': m['confusion_score'],
                'hierarchy': tree,
            }
            print(f'  ATCSA+ACGC TEST ACC={m["accuracy"]*100:.2f}%  F1={m["macro_f1"]:.4f}')

    out = Path('./checkpoints') / f'ucr_{name}.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Saved {out}')
    return results


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--ucr', required=True, choices=list(UCR_DATASETS))
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch-size', type=int, default=32)
    args = p.parse_args()
    run_ucr(args.ucr, epochs=args.epochs, batch_size=args.batch_size)
