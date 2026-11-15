"""Finalize a full-inventory API baseline report without model calls."""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from summarize_api_baseline import summarize


def main(root: Path, output: Path, recovery: Path | None = None, power_roots: list[Path] | None = None) -> None:
    selected = recovery is not None or bool(power_roots)
    if selected:
        if power_roots:
            assert recovery is None, 'Use one selection protocol at a time'
            from power_selected_baseline import build
            state, rows, config = build(root, power_roots, output)
        else:
            from build_selected_baseline import build
            state, rows, config = build(root, recovery, output)
        attempt_note = (f"One selected uninterrupted terminal attempt per available scenario:64 selected from "
                        f"{state['source_attempt_records']} recorded pipeline attempts. "
                        f"{state['excluded_environment_attempts']} environment-interrupted source attempts are preserved. "
                        "Recovery IDs were predeclared from OS/manual suspension evidence, independent of answers and scores. "
                        "First uninterrupted attempts are retained even when they time out or error. See selection.json for source hashes per ID.")
        if state.get('power_state_criterion_version') == 3:
            attempt_note += ' Uniform version3 power auditing excludes full Sleep, restricted DarkWake and manual suspension across every source attempt. Clean transport/execution errors remain selected.'
        if state.get('battery_resume_cases'):
            attempt_note += f" Host power-source variation is documented for cases {state['battery_resume_cases']} in battery-resume-control.json; API timing is descriptive, not a controlled power-source comparison."
    else:
        state = summarize(root)
        config = json.loads((root / 'run-config.json').read_text())
        assert config['ids'] == [i for i in range(1, 66) if i != 62]
        if state['attempt_records'] != 64 or any(k in state['status_counts'] for k in ['pending', 'running']):
            raise RuntimeError('Full 64-scenario inventory has not finished; refusing to finalize partial results.')
        for timing_audit in [*root.glob('environment-timing-audit*.json'), *root.glob('environment-power-audit*.json')]:
            if json.loads(timing_audit.read_text()).get('affected_scenario_ids'):
                raise RuntimeError('Environment-interrupted attempts require reviewed recovery selection before final baseline analysis.')
        rows = pd.read_csv(root / 'summary.csv')
        attempt_note = 'All64 available scenarios were attempted once.'
    assert len(rows) == 64 and rows.scenario_id.is_unique
    evidence_location = ('the original and recovery source directories listed in selection.json'
                         if selected else 'the original run directory')
    output.mkdir(parents=True, exist_ok=True)
    figures = output / 'figures'; figures.mkdir(exist_ok=True)
    complete = rows[rows.status.eq('completed')]
    observed = rows.dropna(subset=['elapsed_seconds'])
    ops = complete.dropna(subset=['tokens_in', 'tokens_out', 'request_duration_sum_ms'])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    counts = rows.status.value_counts()
    axes[0].bar(counts.index, counts.values)
    axes[0].set(ylabel='Scenarios', title='Execution/scoring status; inventory n=64')
    axes[0].tick_params(axis='x', rotation=20)
    for status, group in observed.groupby('status'):
        axes[1].scatter(group.scenario_id, group.elapsed_seconds, label=status)
    axes[1].set(xlabel='Scenario ID (62 absent)', ylabel='Recorded agent elapsed time (s)', title='One analyzed attempt per scenario')
    axes[1].axhline(config['timeout_seconds'], ls='--', color='gray', label='Timeout ceiling')
    axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(figures / 'execution-status-latency.png', dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].scatter(ops.tokens_in, ops.elapsed_seconds)
    axes[0].set(xlabel='Reported cumulative input tokens', ylabel='Recorded agent elapsed time (s)', title=f'Completed runs with operation records; n={len(ops)}')
    axes[1].scatter(ops.elapsed_seconds, ops.request_duration_sum_ms / 1000, label='Recorded request durations')
    limit = max(observed.elapsed_seconds.max(), 1) if len(observed) else 1
    axes[1].plot([0, limit], [0, limit], '--', color='gray', label='y=x reference')
    axes[1].set(xlabel='Recorded agent elapsed time (s)', ylabel='Summed request durations (s)', title='Descriptive timing comparison')
    axes[1].legend(fontsize=8)
    for ax in axes: ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(figures / 'request-tokens-latency.png', dpi=180); plt.close(fig)
    latency = complete.elapsed_seconds.describe(percentiles=[.5, .95]).to_dict()
    timed = complete.dropna(subset=['elapsed_seconds','request_duration_sum_ms'])
    timed = timed[timed.elapsed_seconds.gt(0)]
    request_ratio = (timed.request_duration_sum_ms / 1000 / timed.elapsed_seconds).median()
    code_seconds = complete.code_duration_sum_ms.dropna().median() / 1000
    direct_mcp_seconds = complete.mcp_duration_sum_ms.dropna().median() / 1000
    profile = {'completed_request_records':len(timed),
               'median_request_interval_sum_over_elapsed':float(request_ratio) if math.isfinite(request_ratio) else None,
               'median_code_call_sum_seconds':float(code_seconds) if math.isfinite(code_seconds) else None,
               'median_direct_mcp_call_sum_seconds':float(direct_mcp_seconds) if math.isfinite(direct_mcp_seconds) else None}
    totals = {'operation_records': len(ops), 'tokens_in': int(ops.tokens_in.sum()),
              'tokens_out': int(ops.tokens_out.sum()), 'cost_usd': None,
              'completed_latency_seconds': {k: v if math.isfinite(v) else None for k, v in latency.items()},
              'timing_profile':profile}
    (output / 'metrics.json').write_text(json.dumps({'inventory': state, 'descriptive': totals}, indent=2, allow_nan=False))
    rows.to_csv(output / 'scenario-metrics.csv', index=False)
    status_table = '\n'.join(['| Status | Count |', '|---|---:|'] + [f'| {k} | {v} |' for k, v in state['status_counts'].items()])
    report = f'''# API baseline: full-inventory attempt report

## Protocol

{attempt_note} Inventory:IDs1–65 except missing62. Model: `{config['model']}`. Original code-enabled Stirrup, Docker execution, source `{config['source_commit']}`, no prompt/tool patches and no answer-based retries. Maximum30 turns,64,000 output-token limit, provider-default sampling, {config['timeout_seconds']} s per agent attempt. Input hashes and code image digest are pinned in run-config.json. Local environment and measurement boundaries are in measurement-environment.json. Warmup=0, one analyzed attempt per scenario; remote GPU, dtype and server batch size are undisclosed. Agent elapsed values use time.perf_counter; they are not reliable calendar wall times across host suspension. An environment audit is required when sleep is observed; interrupted attempts must not silently enter a clean baseline.

Ground truth is read after generation for scoring. Results use the upstream static_json evaluator plus a separate stripped-text exact match; team confirmation of the official scoring protocol remains required. Errors and timeouts remain in the inventory.

## Results

{status_table}

- Upstream evaluator passed: {state['evaluator_passed']}/{state['scored']} scored scenarios. Full-inventory pipeline pass rate: {state['evaluator_passed']}/64 = {state['evaluator_passed']/64:.2%}, treating unscored attempts as failures under this budget.
- Stripped-text exact match: {state['strict_text_passed']}/{state['strict_text_scored']} answers available. Full-inventory rate: {state['strict_text_passed']}/64 = {state['strict_text_passed']/64:.2%}. Structured outputs can be semantically equivalent without identical text.
- Completed/scored recorded elapsed time: n={len(complete)}, mean={latency.get('mean', float('nan')):.3f} s, median={latency.get('50%', float('nan')):.3f} s, p95={latency.get('95%', float('nan')):.3f} s. These are different scenarios, not repetitions of one workload. Excluding failures induces selection bias; use the per-scenario/status table alongside these summaries.
- Reported tokens from {len(ops)} completed operation records: input={totals['tokens_in']}, output={totals['tokens_out']}. Failed runs may consume unrecorded tokens, so these are not full billing totals. Cost is unavailable.
- Completed-run timing profile: n={len(timed)}; median reported request-interval sum / agent elapsed={request_ratio:.2%}; median recorded code-call sum={code_seconds:.3f} s; median direct MCP-call sum={direct_mcp_seconds:.3f} s. These separately computed medians are not additive phases. Direct MCP spans do not include every nested call through code execution.

## Interpretation and limitations

This establishes an observed budgeted baseline for the full available inventory. It does not establish untouched held-out accuracy: the team previously inspected benchmark questions/trajectories. There is no optimized-agent comparison in this batch and no GEPA run. Timeouts are censored execution failures, not completed incorrect semantic answers. Preserve the attempt records; recover scoring from saved trajectories if necessary without rerunning paid inference.

Request durations originate from assistant request_start_time/request_end_time; tool durations originate from tool_start_time/tool_end_time. Sums are descriptive and may overlap through nested or concurrent execution. The scatter plot is not an exclusive phase breakdown and does not distinguish GPU compute, network latency, queueing and provider processing. No claim about the remote GPU bottleneck or speedup is supported.

No source question, answer or record text is included in this report. Raw private evidence remains under {evidence_location}. See scenario-metrics.csv, metrics.json, figures, and source run-config.json and per-scenario result/evaluation files.
'''
    (output / 'analysis-report.md').write_text(report)
    (output / 'stats-appendix.md').write_text('''# Statistical scope

The fixed inventory has64 scenarios and one analyzed uninterrupted terminal attempt per scenario. Environment-interrupted attempts, if any, remain separately recorded; they are not best-of-N samples. Counts and per-scenario observations describe that inventory only. Scenarios belong to related task families and have prior team exposure; no iid generalization confidence interval or significance test is justified here. There is no second method for a paired test, and no repeated seeds for stability inference. No multiple-comparison correction is applicable. Elapsed-time quantiles among completed runs exclude failures and must not be interpreted as uncensored service latency. Timeout values are lower bounds on the time a successful completion would have required.
''')
    data_source = 'scenario-metrics.csv'
    (output / 'figure-catalog.md').write_text(f'''# Figure catalog

## figures/execution-status-latency.png
Purpose: distinguish full inventory coverage from successful execution/scoring. Source: {data_source},64 fixed IDs; one analyzed attempt per scenario, no error bars. Notice timeout and other failure counts alongside recorded elapsed times; the dashed ceiling is the timeout budget. Decision: separate infrastructure/budget failures from answer errors before choosing an intervention. No scenario62 exists.

## figures/request-tokens-latency.png
Purpose: compare recorded API request spans and input-token volume with recorded agent elapsed time. Source: completed/scored runs with operation records; n is in the title. One point per heterogeneous scenario, no error bars; y=x is a visual reference, not a fitted model. Decision: measure API waiting separately from local script execution; do not infer remote GPU behavior or exact causal scaling from this scatter plot.
''')
    print(json.dumps(state, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--recovery-root', type=Path)
    p.add_argument('--power-recovery-root', type=Path, action='append')
    args = p.parse_args()
    main(args.root, args.output, args.recovery_root, args.power_recovery_root)
