# Figure catalog

## figures/execution-status-latency.png
Purpose: distinguish full inventory coverage from successful execution/scoring. Source: scenario-metrics.csv,64 fixed IDs; one analyzed attempt per scenario, no error bars. Notice timeout and other failure counts alongside recorded elapsed times; the dashed ceiling is the timeout budget. Decision: separate infrastructure/budget failures from answer errors before choosing an intervention. No scenario62 exists.

## figures/request-tokens-latency.png
Purpose: compare recorded API request spans and input-token volume with recorded agent elapsed time. Source: completed/scored runs with operation records; n is in the title. One point per heterogeneous scenario, no error bars; y=x is a visual reference, not a fitted model. Decision: measure API waiting separately from local script execution; do not infer remote GPU behavior or exact causal scaling from this scatter plot.
