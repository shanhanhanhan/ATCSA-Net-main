#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Batch-1 latency and the parameter totals cited by the manuscript.

Attention time is recorded with CUDA events inside the same forward as the
full network, on one stream. The chunk-size sweep times the attention block
alone, also with CUDA events, so those numbers are not compared with a
perf_counter around a second, separate call.

Parameter counts do not include the optional triplet head. They need no
checkpoint and no GPU.
"""

import json
from pathlib import Path

import torch

from atcsa_model import ATCSANet, CCSTA, architecture_param_counts

NUM_HEADS = 8
OUT = Path('./latency_profile.json')


def attn_matmul_flops(b, c, t, s, heads, lc):
    """QK^T + AV only. n_chunks = ceil(T/Lc), tokens = Lc*S."""
    n_chunks = (t + lc - 1) // lc
    tokens = lc * s
    d = c // heads
    return 2 * b * heads * n_chunks * tokens * tokens * d


def _stats(times):
    t = torch.tensor(times, dtype=torch.float64)
    return {
        'mean_ms': float(t.mean()),
        'std_ms': float(t.std(unbiased=False)),
        'median_ms': float(t.median()),
    }


@torch.no_grad()
def bench_cuda_ms(fn, warmup=30, repeats=100):
    """Device time of ``fn`` via CUDA events. Excludes the host timer."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return _stats(times)


@torch.no_grad()
def bench_forward_with_ccsta(net, x, warmup=30, repeats=100):
    """Time the full forward and the CCSTA call it contains.

    The CCSTA events are recorded by hooks on the same stream, and they are
    read only after the forward's end event has synchronized. The attention
    interval is therefore a subset of that forward.
    """
    attn_box = {}

    def pre(_module, _inputs):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        attn_box['start'] = event

    def post(_module, _inputs, _output):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        attn_box['end'] = event

    hooks = []
    if net.ccsta is not None:
        hooks.append(net.ccsta.register_forward_pre_hook(pre))
        hooks.append(net.ccsta.register_forward_hook(post))
    try:
        for _ in range(warmup):
            net(x)
        torch.cuda.synchronize()
        full_times = []
        attn_times = []
        for _ in range(repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            net(x)
            end.record()
            torch.cuda.synchronize()
            full_times.append(start.elapsed_time(end))
            if net.ccsta is not None:
                attn_times.append(attn_box['start'].elapsed_time(attn_box['end']))
    finally:
        for hook in hooks:
            hook.remove()
    out = {'full_ms': _stats(full_times)}
    if attn_times:
        out['attn_ms'] = _stats(attn_times)
        out['attn_lt_full'] = out['attn_ms']['median_ms'] < out['full_ms']['median_ms']
    return out


def peak_mb(fn):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return float(torch.cuda.max_memory_allocated() / (1024 ** 2))


def millions(counts):
    return {key: {'params': value, 'millions': round(value / 1e6, 3)} for key, value in counts.items()}


def main():
    counts = architecture_param_counts()
    payload = {
        'params': millions(counts),
        'param_note': (
            'flat_5class_ccsta is the single-stage backbone. '
            'coarse_3class_no_ccsta is the router. '
            'binary_expert_ccsta is one fine expert. '
            'deployed_coarse_plus_one_expert is the inference path. '
            'stored_coarse_plus_two_experts is every trained cascade weight. '
            'The optional triplet projection is not included.'
        ),
    }
    print(json.dumps(payload['params'], indent=2))

    if not torch.cuda.is_available():
        payload['gpu'] = None
        payload['latency'] = 'CUDA is not available; parameter counts only.'
        OUT.write_text(json.dumps(payload, indent=2), encoding='utf-8')
        print(payload['latency'])
        return

    torch.backends.cudnn.benchmark = False
    device = torch.device('cuda')
    payload['gpu'] = torch.cuda.get_device_name(0)
    payload['torch'] = torch.__version__
    print('GPU', payload['gpu'])

    flat = ATCSANet(5, use_ccsta=True, use_metric=False).to(device).eval()
    coarse = ATCSANet(3, use_ccsta=False, use_metric=False).to(device).eval()
    expert = ATCSANet(1, use_ccsta=True, use_metric=False).to(device).eval()
    x = torch.randn(1, 1, 128, 128, device=device)

    rows = {}
    for name, net in (('flat_5class_ccsta', flat), ('coarse_3class', coarse), ('binary_expert', expert)):
        timed = bench_forward_with_ccsta(net, x)
        timed['mem_mb'] = peak_mb(lambda n=net: n(x))
        timed['params'] = sum(p.numel() for p in net.parameters())
        rows[name] = timed

    def deployed():
        coarse(x)
        expert(x)

    rows['deployed_coarse_plus_one_expert'] = {
        'full_ms': bench_cuda_ms(deployed),
        'mem_mb': peak_mb(deployed),
        'params': counts['deployed_coarse_plus_one_expert'],
    }

    with torch.no_grad():
        feat = expert.conv4(expert.conv3(expert.conv2(expert.conv1(x))))
    b, c, t, s = feat.shape
    lc_rows = []
    for lc in (1, 2, 4, 8, t):
        block = CCSTA(c, NUM_HEADS, chunk_size=lc).to(device).eval()
        with torch.no_grad():
            block.rho.fill_(1.0)
        lc_rows.append({
            'lc': 'full' if lc == t else lc,
            'isolated_module_ms': bench_cuda_ms(lambda module=block: module(feat)),
            'attn_matmul_flops': attn_matmul_flops(b, c, t, s, NUM_HEADS, lc),
        })
    full_ms = lc_rows[-1]['isolated_module_ms']['median_ms']
    chunk_ms = next(row['isolated_module_ms']['median_ms'] for row in lc_rows if row['lc'] == 2)
    payload.update({
        'feat_shape': [b, c, t, s],
        'models': rows,
        'lc': lc_rows,
        'chunk_vs_full_latency_reduction_pct': (100.0 * (full_ms - chunk_ms) / full_ms) if full_ms else None,
        'measurement': (
            'CUDA events, batch 1, eval mode, cudnn.benchmark off. '
            'Model rows time CCSTA inside that forward. '
            'The lc rows time an isolated CCSTA block and are only compared with each other.'
        ),
    })
    OUT.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    summary = {
        'params_m': {key: item['millions'] for key, item in payload['params'].items()},
        'flat_full_median_ms': rows['flat_5class_ccsta']['full_ms']['median_ms'],
        'expert_full_median_ms': rows['binary_expert']['full_ms']['median_ms'],
        'expert_attn_median_ms': rows['binary_expert']['attn_ms']['median_ms'],
        'expert_attn_inside_full': rows['binary_expert']['attn_lt_full'],
        'deployed_median_ms': rows['deployed_coarse_plus_one_expert']['full_ms']['median_ms'],
        'lc2_vs_full_reduction_pct': payload['chunk_vs_full_latency_reduction_pct'],
        'lc': [
            (row['lc'], round(row['isolated_module_ms']['median_ms'], 3), row['attn_matmul_flops'])
            for row in lc_rows
        ],
    }
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
