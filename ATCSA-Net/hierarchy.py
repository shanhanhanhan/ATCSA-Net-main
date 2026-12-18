#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Confusion-guided hierarchy construction (manuscript Algorithm 1)."""

from __future__ import annotations

import numpy as np

# Depths 0, 1, 2. A node at depth >= MAX_DEPTH is a leaf, so D_max = 3.
TAU_BY_DEPTH = (0.12, 0.08, 0.05)
TAU_STOP = 0.05
MAX_DEPTH = 3


def symmetric_scores(cm):
    """Row-stochastic confusion, then s_ij = (C_ij + C_ji) / 2."""
    cm = np.asarray(cm, dtype=np.float64)
    row_sum = cm.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    prob = cm / row_sum
    scores = 0.5 * (prob + prob.T)
    np.fill_diagonal(scores, 0.0)
    return scores


def _connected_components(nodes, edges):
    parent = {n: n for n in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in edges:
        a, b = find(i), find(j)
        if a != b:
            parent[b] = a
    groups = {}
    for n in nodes:
        groups.setdefault(find(n), []).append(n)
    comps = [sorted(v) for v in groups.values()]
    comps.sort(key=lambda g: (g[0], g))
    return comps


def _normalized_cut_bipartition(nodes, scores):
    """Shi-Malik bipartition. Confusion score is the edge similarity."""
    nodes = list(nodes)
    n = len(nodes)
    if n <= 1:
        return [nodes]
    if n == 2:
        return [[nodes[0]], [nodes[1]]]

    weight = np.zeros((n, n), dtype=np.float64)
    for a, i in enumerate(nodes):
        for b, j in enumerate(nodes):
            if a != b:
                weight[a, b] = scores[i, j]
    degree = weight.sum(axis=1)
    if not np.any(degree > 1e-12):
        mid = n // 2
        ordered = sorted(nodes)
        return [ordered[:mid], ordered[mid:]]

    inv_sqrt = np.zeros_like(degree)
    nz = degree > 1e-12
    inv_sqrt[nz] = 1.0 / np.sqrt(degree[nz])
    scale = np.diag(inv_sqrt)
    laplacian = np.eye(n) - scale @ weight @ scale
    laplacian = 0.5 * (laplacian + laplacian.T)
    _, vectors = np.linalg.eigh(laplacian)
    direction = vectors[:, 1]
    left = [nodes[i] for i in range(n) if direction[i] >= 0]
    right = [nodes[i] for i in range(n) if direction[i] < 0]
    if not left or not right:
        order = [nodes[i] for i in np.argsort(direction)]
        mid = n // 2
        left, right = order[:mid], order[mid:]
    left = sorted(left)
    right = sorted(right)
    return [left, right]


def _leaf(members):
    return {'members': [int(m) for m in members], 'children': []}


def build_hierarchy(cm, tau_by_depth=TAU_BY_DEPTH, tau_stop=TAU_STOP, max_depth=MAX_DEPTH):
    """Recursive confusion-graph hierarchy.

    A subset is a leaf when it is a singleton, the depth limit is reached,
    or every pairwise confusion score is below ``tau_stop``. Otherwise the
    thresholded graph is split into connected components. A single component
    is bipartitioned by normalized cut.
    """
    cm = np.asarray(cm)
    scores = symmetric_scores(cm)
    classes = list(range(cm.shape[0]))

    def recurse(members, depth):
        members = sorted(int(m) for m in members)
        if len(members) <= 1 or depth >= max_depth:
            return _leaf(members)
        pair_scores = [
            scores[i, j]
            for a, i in enumerate(members)
            for j in members[a + 1:]
        ]
        if pair_scores and max(pair_scores) < tau_stop:
            return _leaf(members)

        tau = tau_by_depth[depth] if depth < len(tau_by_depth) else tau_by_depth[-1]
        edges = [
            (i, j)
            for a, i in enumerate(members)
            for j in members[a + 1:]
            if scores[i, j] >= tau
        ]
        comps = _connected_components(members, edges)
        if len(comps) == 1:
            comps = _normalized_cut_bipartition(members, scores)
        comps = [sorted(c) for c in comps if c and set(c) != set(members)]
        if len(comps) < 2:
            return _leaf(members)
        comps.sort(key=lambda g: (g[0], g))
        return {
            'members': members,
            'children': [recurse(group, depth + 1) for group in comps],
        }

    return recurse(classes, 0)


def node_key(members):
    return 'n_' + '_'.join(str(int(m)) for m in members)


def n_outputs(node):
    if node['children']:
        return len(node['children'])
    return len(node['members'])


def iter_decision_nodes(node, is_root=True):
    """Classifiers: internal nodes, and multi-class leaves."""
    if node['children']:
        yield node, is_root
        for child in node['children']:
            yield from iter_decision_nodes(child, False)
    elif len(node['members']) > 1:
        yield node, is_root


def final_class_node(node):
    """True when this head chooses the dataset label, not a coarser group."""
    if not node['children']:
        return len(node['members']) > 1
    return all((not child['children']) and len(child['members']) == 1 for child in node['children'])


def local_target(node, label):
    label = int(label)
    if node['children']:
        for index, child in enumerate(node['children']):
            if label in child['members']:
                return index
        raise ValueError(f'label {label} is not in node {node["members"]}')
    return list(node['members']).index(label)


def predict_slot(logits_row, n_out):
    row = np.asarray(logits_row, dtype=np.float64).reshape(-1)
    if n_out == 2 and row.size == 1:
        return int(row[0] > 0.0)
    return int(np.argmax(row))


def route_one(tree, logits_of, label, oracle):
    """Top-down route.

    ``oracle=False`` follows predicted branches (deployed inference).
    ``oracle=True`` follows the ground-truth superclass until the head that
    emits the class label, which is still predicted (in-group evaluation).
    """
    node = tree
    while True:
        if not node['children']:
            if len(node['members']) == 1:
                return int(node['members'][0])
            slot = predict_slot(logits_of(node_key(node['members'])), len(node['members']))
            return int(node['members'][slot])
        n_out = len(node['children'])
        if oracle and not final_class_node(node):
            slot = next(
                index for index, child in enumerate(node['children'])
                if int(label) in child['members']
            )
        else:
            slot = predict_slot(logits_of(node_key(node['members'])), n_out)
        node = node['children'][slot]


def format_tree(node, indent=0):
    lines = [' ' * indent + str(list(node['members']))]
    for child in node['children']:
        lines.append(format_tree(child, indent + 2))
    return '\n'.join(lines)


def legacy_paper_tree():
    """Frozen five-class topology used by checkpoints saved before hierarchy.json.

    Child order matches the original coarse head: {0,4} / {2,3} / {1}.
    """
    def leaf(members):
        return {'members': list(members), 'children': []}

    return {
        'members': [0, 1, 2, 3, 4],
        'children': [
            {'members': [0, 4], 'children': [leaf([0]), leaf([4])]},
            {'members': [2, 3], 'children': [leaf([2]), leaf([3])]},
            leaf([1]),
        ],
    }
