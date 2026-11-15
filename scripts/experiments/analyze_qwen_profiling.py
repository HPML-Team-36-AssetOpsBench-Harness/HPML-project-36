"""Offline descriptive analysis of the exported Colab measurements."""
import argparse
import itertools
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main(root: Path) -> None:
    env = json.loads((root / 'environment.json').read_text())
    assert env['warmup'] == 2 and env['repeats'] == 5 and env['new_tokens'] == 32
    assert env['contexts'] == [128, 512, 2048] and env['batches'] == [1, 4]
    local = json.loads((root.parent / 'HPML_Qwen_GPU_Profiling.ipynb').read_text())
    executed = json.loads((root / 'HPML_Qwen_GPU_Profiling.executed.ipynb').read_text())
    assert [c['source'] for c in local['cells']] == [c['source'] for c in executed['cells']]
    code_cells = [c for c in executed['cells'] if c['cell_type'] == 'code']
    assert len(code_cells) == 8 and all(c.get('execution_count') is not None for c in code_cells)
    assert not any(o.get('output_type') == 'error' for c in code_cells for o in c.get('outputs', []))
    raw = pd.read_csv(root / 'inference_raw.csv')
    keys = ['arm', 'context_tokens', 'batch_size']
    assert len(raw) == 90 and raw.status.eq('ok').all()
    assert not raw.duplicated(keys + ['repeat']).any()
    expected = set(itertools.product(['eager_no_cache', 'eager_cache', 'sdpa_cache'], env['contexts'], env['batches']))
    assert set(raw[keys].itertuples(index=False, name=None)) == expected
    assert raw.groupby(keys)['repeat'].apply(lambda x: set(x) == set(range(5))).all()
    assert raw.groupby(keys).size().eq(env['repeats']).all()
    assert raw.new_tokens_per_request.eq(env['new_tokens']).all()
    assert np.isfinite(raw.latency_s).all() and raw.latency_s.gt(0).all()
    summary = raw.groupby(keys).agg(
        n=('latency_s', 'size'), mean_s=('latency_s', 'mean'),
        sd_s=('latency_s', 'std'), throughput=('output_tokens_per_s', 'mean'),
        memory_GiB=('peak_allocated_GiB', 'max')).reset_index()
    summary.to_csv(root / 'analysis-descriptive.csv', index=False)
    wide = summary.pivot(index=['context_tokens', 'batch_size'], columns='arm', values='mean_s')
    effects = pd.DataFrame({
        'cache_speedup': wide.eager_no_cache / wide.eager_cache,
        'sdpa_speedup_with_cache': wide.eager_cache / wide.sdpa_cache,
        'combined_speedup': wide.eager_no_cache / wide.sdpa_cache,
    })
    effects.to_csv(root / 'analysis-effects.csv')
    figures = root / 'figures'; figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for batch, ax in zip([1, 4], axes):
        for arm, group in summary[summary.batch_size.eq(batch)].groupby('arm'):
            ax.errorbar(group.context_tokens, group.mean_s, yerr=group.sd_s, marker='o', capsize=3, label=arm)
        ax.set(xlabel='Input tokens', ylabel='Generation latency (s, log scale)', yscale='log', title=f'Batch {batch}; 32 new tokens')
        ax.grid(alpha=.25); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(figures / 'generation-latency.png', dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for batch in [1, 4]:
        for arm, group in summary[summary.batch_size.eq(batch)].groupby('arm'):
            label = f'{arm}; batch {batch}'
            axes[0].plot(group.context_tokens, group.throughput, marker='o', label=label)
            axes[1].plot(group.context_tokens, group.memory_GiB, marker='o', label=label)
    axes[0].set(xlabel='Input tokens', ylabel='Output tokens/s', title='Total batch throughput')
    axes[1].set(xlabel='Input tokens', ylabel='Peak allocated memory (GiB)', title='Measured generation peak')
    for ax in axes: ax.grid(alpha=.25); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(figures / 'throughput-memory.png', dpi=180); plt.close(fig)
    trace_summary = {}
    mm_times = {}
    for arm in ['eager_no_cache', 'sdpa_cache']:
        doc = json.loads((root / f'trace_{arm}.json').read_text())
        durations = Counter()
        count = 0
        for event in doc['traceEvents']:
            if event.get('cat') == 'kernel':
                durations[event['name']] += event.get('dur', 0)
                count += 1
        assert count > 0
        if arm == 'sdpa_cache':
            assert any('fmha_cutlass' in name and 'sm75' in name for name in durations)
        table_text = (root / f'operators_{arm}.txt').read_text()
        mm_times[arm] = re.search(r'^\s*aten::mm\s+(.+)$', table_text, re.M).group(1).split()[5]
        trace_summary[arm] = {'kernel_events': count, 'summed_kernel_seconds': sum(durations.values()) / 1e6,
                              'top_kernels': [{'name': k, 'seconds': v / 1e6} for k, v in durations.most_common(8)]}
        del doc
    (root / 'trace-summary.json').write_text(json.dumps(trace_summary, indent=2))
    q = pd.read_csv(root / 'quality.csv')
    assert len(q) == 18 and not q.duplicated(['arm', 'id']).any()
    assert set(q.arm) == {'eager_cache', 'eager_no_cache', 'sdpa_cache'}
    recomputed = q.prediction.eq(q.expected)
    assert q.exact_match.eq(recomputed).all() and recomputed.all()
    assert q.pivot(index='id', columns='arm', values='prediction').nunique(axis=1).eq(1).all()
    quality = q.groupby('arm').exact_match.agg(['sum', 'count'])
    table = ['| Context | Batch | Eager no cache, s | Eager cache, s | SDPA cache, s | Cache speedup | SDPA speedup | Combined |',
             '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for (context, batch), effect in effects.iterrows():
        cells = summary[(summary.context_tokens == context) & (summary.batch_size == batch)].set_index('arm')
        values = [f'{cells.loc[a, "mean_s"]:.3f} ± {cells.loc[a, "sd_s"]:.3f}' for a in ['eager_no_cache', 'eager_cache', 'sdpa_cache']]
        table.append(f'| {context} | {batch} | ' + ' | '.join(values) +
                     f' | {effect.cache_speedup:.2f}× | {effect.sdpa_speedup_with_cache:.2f}× | {effect.combined_speedup:.2f}× |')
    report = f'''# Qwen GPU profiling: observed results

Source: exported Colab result bundle, completed {env['completed_at_utc']}. All 18 configurations completed: 90 timed measurements, no OOM. Eight notebook code cells executed without an error; executed notebook source matches the local notebook.

## Configuration and comparison

{env['model']} revision `{env['revision']}`, {env['dtype']}, {env['gpu']} ({env['vram_bytes']} bytes VRAM). Python {env['python']}; PyTorch {env['torch']}; CUDA {env['cuda']}; Transformers {env['transformers']}. See environment.json and pip-freeze.txt for full versions. Model loading took {env['model_load_seconds']:.3f} s and is excluded from timing.

Primary metric: synchronized generation wall time (lower is better), exactly 32 new tokens. Each configuration uses 2 warmups and 5 timed repetitions in one GPU allocation; configuration order randomized once with seed {env['seed']}. Tokenization, loading, profiler and telemetry are excluded. Compare cache on/off at fixed eager attention; compare SDPA/eager with cache enabled. Effect sizes below are ratios of mean latency. Batching changes total throughput and batch latency.

## Numeric results

''' + '\n'.join(table) + f'''

## Trace evidence and interpretation

The separately instrumented 512-token, batch-1 traces contain actual CUDA kernel events. Eager/no-cache and SDPA/cache change two settings together, so the trace pair supports a combined comparison; the timing matrix isolates cache and SDPA effects. Operator tables show aten::mm CUDA time of {mm_times['eager_no_cache']} versus {mm_times['sdpa_cache']}. SDPA uses a CUTLASS memory-efficient attention kernel on sm75; do not describe this run as FlashAttention-2. Kernel duration sums are not exclusive end-to-end phase timings. Profiler wrapper percentages can exceed 100%; do not add wrapper and child/operator/kernel times.

Caching avoids recomputing the full prior sequence for each new token. The large improvement at long context, alongside reduced matrix multiplication time in the combined trace, supports keeping caching enabled. SDPA provides an additional measured improvement at every tested batch/context pair. This single shared Colab allocation does not establish hardware-independent speedups or a roofline classification such as memory-bound versus compute-bound.

## Quality and limits

''' + quality.to_string() + '''

All three arms returned the same correct labels on six public synthetic maintenance examples. This is a basic regression check, not AssetOpsBench accuracy, and does not establish output equivalence on real data. Raw predictions are in quality.csv.

These results concern Qwen2.5-3B local inference. They cannot be applied to the remote Qwen3.8-max API or end-to-end Stirrup latency/accuracy. Only one session/model-loading event was measured; no repeated allocations or benchmark task runs are available. Next, retain cache+SDPA as the measured local configuration and evaluate agent/tool compatibility before using the small model for scenario accuracy.
'''
    (root / 'analysis-report.md').write_text(report)
    (root / 'stats-appendix.md').write_text('''# Statistical scope

Unit: timed generation within a configuration in one GPU allocation. Reported n=5, arithmetic mean and sample standard deviation (ddof=1). All configurations have complete repeats. Effect size: ratio of mean wall time, not mean of paired ratios. Raw repeat indices across configurations are not matched experimental blocks.

Inference is blocked: the repetitions are serial samples from one runtime, not independent GPU allocations, seeds or tasks. No p-values, confidence intervals for generalization, or significance claims are reported. No multiplicity correction is applicable because no hypothesis tests were performed. All six configuration contrasts are shown rather than selecting the largest effect. Stable generalization requires repeated independent allocations and real task-level accuracy checks.
''')
    (root / 'figure-catalog.md').write_text('''# Figure catalog

## figures/generation-latency.png
Purpose: distinguish cache and attention effects across input lengths and batch sizes. Source: inference_raw.csv; means ± sample SD, n=5 per point, log y-axis. Observe widening no-cache cost at long context and lower SDPA/cache times. Decision: keep cache enabled and test SDPA as the local backend. Fixed 32-token generation; no claim about agent accuracy or other GPUs.

## figures/throughput-memory.png
Purpose: expose throughput/memory tradeoffs rather than judging batching only by latency. Source: the same 90 measurements; mean total output-token throughput, maximum allocated-memory peak across five repeats, no uncertainty bands. Observe how batch 4 increases cache-enabled throughput with additional memory. Decision: select batching only under a stated latency and memory budget. Allocated memory is not reserved memory or total nvidia-smi usage.
''')
    print('Validated 90 measurements; wrote descriptive tables, trace summary, figures and analysis notes.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    main(parser.parse_args().root)
