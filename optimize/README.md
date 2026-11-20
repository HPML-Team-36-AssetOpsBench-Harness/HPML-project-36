# GEPA for the label-once code writer

The entry point is `python -m optimize.run_gepa`. It starts from the robust label-once agent with two exploration rounds, scheme examples, code guidelines, the term report and tag checks. When execution succeeds with complete, empty contributing IDs and the existing zero-count check finds an all-zero or empty answer (including an empty list), the writer sees its previous code and answer and gets one rewrite. A parse or execution failure preserves the previous prediction. Both arms use this policy. The original writer instruction fixes the answer shape to the question (a scalar or a dictionary with the requested keys). GEPA can append only predefined filtering, grouping and deduplication rules.

GEPA searches on the specified training IDs. The reflection model receives the current instruction and fixed training outcome categories. After search, the seed and one frozen finalist answer the same validation questions with the same task model, tools, settings and scorer. The finalist is selected only if its mean per-scenario closeness is strictly higher. A tie retains the seed. Whole-answer strict passes are reported separately. Each arm runs once per question, so small differences can reflect sampling variation.

Pass the baseline's task model, tag cache (`--tags-file`), temperature, reasoning setting and token limit. Supply a reflection model, training IDs, run name and search budget. `--val-ids` defaults to the full validation split. `--max-metric-calls` governs GEPA search. Final validation adds up to two agent runs per validation ID, and the metric-call budget is not a dollar limit. When the finalist instruction is unchanged, the two arms share one run.

Private outputs are written under `HARNESS_OUT_DIR`. `train_rollouts.jsonl` appends one record per scored training prediction, including repeats and regressions. Each record identifies the scenario, arm and instruction hash, and saves the final code, submitted answer, outcome, closeness and strict pass. Candidates rejected on a minibatch have records only for the questions actually evaluated. Reflection receives no raw rollout records. `result.json` records the paired scores, strict passes, instruction hashes and selection. `program.json` contains the selected program. To reload with the baseline runner, use `--program-file` with the original models and cache, `--program label_once --robust-code --rewrite-zero-once --scheme-examples --tag-check --explore-rounds 2`, and the same reasoning, temperature and token settings. Keep the companion program.profile.json beside the program so the runner can check the settings before execution. Keep review rounds at zero. Test scenarios stay reserved for final evaluation.

## Evidence-triggered second exploration

The paired experiment uses the Alex small-model options with a shared first probe and counting writer. The three arms always request a second probe, stop after the first probe, or request a second probe when the first leaves an evidence gap. The legacy `--explore-rounds 2` configuration remains available as a separate historical reference. The experimental fixed-two arm includes the shared evidence prompt.

The first probe proposes structured raw-field, tag-class, directed-relation and grouping checks alongside its exploration snippet. The harness evaluates the structured checks directly against the frozen rows. It looks for support for each check, overlapping support across checks, and check kinds required by explicit grouping, relation or state wording. The adaptive arm requests a follow-up for a failed or empty snippet, invalid checks, missing check kinds, unsupported conditions or an empty intersection. The follow-up sees the original findings and the check results. Positive support verifies the proposed checks. The model can still miss a required condition or choose a wrong interpretation.

Develop the gate on training IDs first. Then use a unique run name and the same frozen Sonnet tag cache and worked-example pool as Alex's small-model configuration for the paired validation.

```bash
env -u LM_REASONING uv run --frozen python -m harness.run \
  --split val --program label_once --compare-exploration --threads 1 --repeats 2 \
  --task-model tokenrouter/qwen/qwen3.5-9b --tag-model anthropic/claude-sonnet-5 \
  --tags-file "$SONNET_TAG_CACHE" --examples-run "$ALEX_TRAINING_RUNS" \
  --scheme-examples --tag-check --robust-code --worked-examples 3 --exact-samples \
  --literal-check --helpers --max-tokens 32000 --name qwen9b-evidence-val
```

`ALEX_TRAINING_RUNS` is the comma-separated set of earlier training-run directories under `HARNESS_OUT_DIR`. Omitting `--examples-run` uses the default training pool. A single arm can be run with `--exploration-policy fixed-two`, `fixed-one`, or `evidence`. Both experiment entry points accept train and validation only.

The default design shown runs 78 validation rollouts. Arm order is shuffled with seed zero within each question and repeat. `exploration-config.json` records the settings and tag hash. `summary.jsonl` records per-question scores, latency, token counts, evidence decisions and writer attempt outcomes. Private per-rollout JSON retains the bounded exploration transcript. `exploration-comparison.json` aggregates each arm. Exploration rounds count predictor invocations, and LM calls count completed response histories. The reported USD field covers provider responses with a billed cost. Compare `priced_responses` with `calls` for coverage. The experiment adds no tagging calls.

For the eventual decision, check strict passes and paired Closeness before interpreting any cost or latency change. Compare the adaptive arm with both fixed controls, and inspect cases where it skipped the second probe and regressed. No hosted measurements are included in this change.
