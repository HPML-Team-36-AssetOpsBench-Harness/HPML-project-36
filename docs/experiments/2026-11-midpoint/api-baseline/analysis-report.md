# API baseline: full-inventory attempt report

## Protocol

One selected uninterrupted terminal attempt per available scenario:64 selected from 71 recorded pipeline attempts. 7 environment-interrupted source attempts are preserved. Recovery IDs were predeclared from OS/manual suspension evidence, independent of answers and scores. First uninterrupted attempts are retained even when they time out or error. See selection.json for source hashes per ID. Uniform version3 power auditing excludes full Sleep, restricted DarkWake and manual suspension across every source attempt. Clean transport/execution errors remain selected. Host power-source variation is documented for cases [28] in battery-resume-control.json; API timing is descriptive, not a controlled power-source comparison. Inventory:IDs1–65 except missing62. Model: `tokenrouter/qwen/qwen3.8-max`. Original code-enabled Stirrup, Docker execution, source `566b9296a02fee21817665933ea1e5332f1371cd`, no prompt/tool patches and no answer-based retries. Maximum30 turns,64,000 output-token limit, provider-default sampling, 600 s per agent attempt. Input hashes and code image digest are pinned in run-config.json. Local environment and measurement boundaries are in measurement-environment.json. Warmup=0, one analyzed attempt per scenario; remote GPU, dtype and server batch size are undisclosed. Agent elapsed values use time.perf_counter; they are not reliable calendar wall times across host suspension. An environment audit is required when sleep is observed; interrupted attempts must not silently enter a clean baseline.

Ground truth is read after generation for scoring. Results use the upstream static_json evaluator plus a separate stripped-text exact match; team confirmation of the official scoring protocol remains required. Errors and timeouts remain in the inventory.

## Results

| Status | Count |
|---|---:|
| completed | 47 |
| timeout | 15 |
| agent_error | 2 |

- Upstream evaluator passed: 5/47 scored scenarios. Full-inventory pipeline pass rate: 5/64 = 7.81%, treating unscored attempts as failures under this budget.
- Stripped-text exact match: 4/47 answers available. Full-inventory rate: 4/64 = 6.25%. Structured outputs can be semantically equivalent without identical text.
- Completed/scored recorded elapsed time: n=47, mean=294.938 s, median=266.356 s, p95=539.530 s. These are different scenarios, not repetitions of one workload. Excluding failures induces selection bias; use the per-scenario/status table alongside these summaries.
- Reported tokens from 47 completed operation records: input=15683787, output=399482. Failed runs may consume unrecorded tokens, so these are not full billing totals. Cost is unavailable.
- Completed-run timing profile: n=47; median reported request-interval sum / agent elapsed=91.29%; median recorded code-call sum=1.042 s; median direct MCP-call sum=1.094 s. These separately computed medians are not additive phases. Direct MCP spans do not include every nested call through code execution.

## Interpretation and limitations

This establishes an observed budgeted baseline for the full available inventory. It does not establish untouched held-out accuracy: the team previously inspected benchmark questions/trajectories. There is no optimized-agent comparison in this batch and no GEPA run. Timeouts are censored execution failures, not completed incorrect semantic answers. Preserve the attempt records; recover scoring from saved trajectories if necessary without rerunning paid inference.

Request durations originate from assistant request_start_time/request_end_time; tool durations originate from tool_start_time/tool_end_time. Sums are descriptive and may overlap through nested or concurrent execution. The scatter plot is not an exclusive phase breakdown and does not distinguish GPU compute, network latency, queueing and provider processing. No claim about the remote GPU bottleneck or speedup is supported.

No source question, answer or record text is included in this report. Raw private evidence remains under the original and recovery source directories listed in selection.json. See scenario-metrics.csv, metrics.json, figures, and source run-config.json and per-scenario result/evaluation files.
