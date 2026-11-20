# Small-model improvements for Qwen 3.5 9B, 2026-11-18

Scenario IDs and scores only. This follows [results-2026-11-18-qwen-small-model.md](results-2026-11-18-qwen-small-model.md). The literature review behind these choices, with a ranked list of further ideas, is [research-small-model-methods-2026-11-18.md](research-small-model-methods-2026-11-18.md). The full setup, all four options, was then run once on test (19 scenarios, 2 runs each); see [Test, run once](#test-run-once).

**Headline:** across the 32 held-out questions (validation and test), the 9B with all options scores **0.428**. That is level with stirrup on Opus 5 (0.456, p = 0.62) and on Sonnet 5 (0.436, p = 0.91), and clearly above stirrup on the same 9B (0.227, p = 0.010).

## The problem

On training, Qwen's code counted no rows at all in 41-64% of runs. Claude Sonnet 5 never does this on the same harness and tags.
- **Near-miss strings:** 82% of those runs contain strings that almost match the data, such as `'repair'` for `'Repair'`, `'haspatient'` for `'hasPatient'`, or `'/protectingobject/wearprotectingobject'`.
- **Relations parsed as text:** some runs parse relations as text, because the prompt showed compact sample rows instead of the real dicts.
- **Headroom:** fixing every zero-count run would lift a 0.362 training run to about 0.60, as an upper bound.

## New options in `harness/run.py`

All are off by default, so the Sonnet setup is unchanged. They are meant for small models together with `--robust-code`.

| Flag | What it does |
|---|---|
| `--worked-examples K` | Shows K training questions that a stronger model answered with closeness of at least 0.9, with its code (`harness/examples.py`).<br>- Examples are picked by word overlap, and a scenario never sees its own example (leave-one-out).<br>- They are never drawn from validation or test.<br>- The pool holds 11 questions from earlier Sonnet 5 and Opus 5 training runs. |
| `--exact-samples` | Shows 10 sample rows exactly as `aggregate(rows)` receives them, instead of the compact `[text, class]` and `a -type-> b` form. |
| `--literal-check` | When the code counts nothing, it first rewrites strings that match exactly one class or relation type once case, spaces and slashes are ignored. This uses no model call, and the rewrite is kept only if the code then counts rows and its format is clean. Otherwise it asks again, up to twice, naming the code's strings that don't match the data and their exact forms. |
| `--helpers` | Defines `find_entities`, `has_entity`, `find_relations` and `entity_classes` in the code's scope and documents them in the prompt.<br>- They accept class names in any case or spacing.<br>- They follow the MaintIE hierarchy (`UndesirableState` includes `DegradedState` and `FailedState`).<br>- On unknown names they raise errors that name the closest valid classes. |

## Results

All runs use Qwen 3.5 9B with thinking on, Sonnet 5's one-time tags, and `--scheme-examples --tag-check --robust-code`. Each row adds one option to the row above it.

| Setup | Training (23, 1 run) | Training runs that counted nothing | Validation (13, 2 runs) |
|---|---|---|---|
| Earlier best | 0.333 | 15 of 23 | 0.297 |
| + `--worked-examples 3` | 0.369 | 9 of 23 | not run |
| + `--exact-samples` | 0.486 | 6 of 23 | 0.396 |
| + `--literal-check` | 0.514 | 1 of 23 | 0.410 |
| + `--helpers` (all options) | **0.529** | 2 of 23 | **0.421** |

Validation references:

| Setup | Validation |
|---|---|
| Stirrup, Opus 5 | 0.577 |
| Ours, Sonnet 5 | 0.581 |
| Stirrup, Sonnet 5 | 0.403 |
| Stirrup, Qwen 3.5 9B | 0.217 |

Paired sign-flip tests on validation, all options against:
- stirrup on Qwen 9B: higher on 11 scenarios, lower on 2, p = 0.031;
- our earlier 9B: p = 0.31;
- stirrup on Sonnet 5: tied (p = 0.86);
- stirrup on Opus 5: below (p = 0.13).

The full setup was chosen for the test run because it was best on both training and validation. The three combinations are within noise of each other, though.

**Reading:**
- **The new options hold up on validation:** about +0.12, from 0.30 to 0.42. That puts the 9B level with stirrup on Sonnet 5 and well above stirrup on the same 9B.
- **The three combinations are within noise of each other** on 13 validation scenarios.
- **The main source of the gain is `--exact-samples`.**
- **`--literal-check` and `--helpers` nearly remove zero-count runs,** but most rescued runs still count the wrong rows. So the remaining gap is mostly how the question is interpreted, not how the data is read.

## Test, run once

The full setup on the 19 test scenarios, 2 runs each. The first part was cut off after 22 of its 38 runs, and the 15 missing second runs were completed with the identical setup (`final_qwen9b_on_all_helpers`, `_p2`).

| Setup | All 19 | Without kind B (12) | Kind B (7) |
|---|---|---|---|
| Stirrup, Opus 5 (1 run) | 0.374 | 0.409 | 0.314 |
| Stirrup, Sonnet 5 (1 run) | 0.458 | 0.520 | 0.351 |
| Ours, Sonnet 5 (2 runs) | 0.585 | 0.680 | 0.422 |
| Stirrup, Qwen 3.5 9B, thinking off (1 run) | 0.234 | 0.258 | 0.193 |
| Ours 9B, earlier best (2 runs) | 0.380 | 0.418 | 0.315 |
| **Ours 9B, all options (2 runs)** | **0.433** | **0.533** | 0.262 |

Kind B is the 7 scenarios whose answer keys no reading of the question reproduces: 2, 7, 32, 34, 42, 58 and 64.

**Validation and test together (32 scenarios):**

| Setup | Validation (13) | Test (19) | Both (32) |
|---|---|---|---|
| Ours, Sonnet 5 | 0.581 | 0.585 | 0.583 |
| Stirrup, Opus 5 | 0.577 | 0.374 | 0.456 |
| Stirrup, Sonnet 5 | 0.403 | 0.458 | 0.436 |
| **Ours 9B, all options** | 0.421 | 0.433 | **0.428** |
| Ours 9B, earlier best | 0.297 | 0.380 | 0.346 |
| Stirrup, Qwen 3.5 9B | 0.217 | 0.234 | 0.227 |

Paired sign-flip tests over both splits, all options against:

| Compared with | Scores | Higher / lower on | p |
|---|---|---|---|
| Stirrup on Qwen 9B | 0.428 vs 0.227 | 26 / 5 | **0.010** |
| Our earlier 9B | 0.428 vs 0.346 | 18 / 10 | 0.20 |
| Stirrup on Sonnet 5 | 0.428 vs 0.436 | 15 / 15 | 0.91 |
| Stirrup on Opus 5 | 0.428 vs 0.456 | 15 / 14 | 0.62 |

- **Solid:** the 9B with our harness clearly beats stirrup on the same 9B.
- **Level, not better:** it is statistically level with stirrup running on Opus 5 and on Sonnet 5, using a 9B open model at about $0.01 per question.
- **On the 12 test questions whose keys match their questions,** it scores 0.533, above stirrup on Opus 5 (0.409) and Sonnet 5 (0.520).
- **Caveats:**
  - The answers come from Sonnet 5's one-time tags.
  - Stirrup's big-model numbers are single runs.
  - The test split had already been used for six earlier Qwen setups.

## How to run

```
uv run python -m harness.run --program label_once --explore-rounds 2 --repeats 2 \
  --task-model tokenrouter/qwen/qwen3.5-9b --tag-model anthropic/claude-sonnet-5 \
  --scheme-examples --tag-check --robust-code --worked-examples 3 --exact-samples --literal-check --helpers \
  --baseline-model claude-opus-5 --threads 3 --max-tokens 32000 --split val --name <run name>
```

Export the professor's TokenRouter key as `TOKENROUTER_API_KEY`. Runs are named `t1`-`t5` (training) and `v3`, `v5`, `v6` (validation) in `harness_runs/`.

## Ideas for the next improvements

These come from the research report.

1. **Execution-filtered voting.** Draw 4-8 samples, drop runs that errored or counted nothing, take the plurality, and fall back to the answer closest to the others under the closeness metric. Expected +0.02 to +0.06. Mixing thinking-on and thinking-off samples gives votes with less correlated errors.
2. **Retry with executed facts instead of a bare re-ask.** Tell the model which helper call or string matched 0 of 1,076 rows, the nearest valid strings with their row counts, and one raw row.
3. **Put the vocabulary in the code's namespace.** Add `CLASSES` and `REL_TYPES` constants with row counts, plus 5-10 candidate strings fuzzy-matched to the question.
4. **A shorter, better-aimed prompt.**
   - Our agent sends about 60k input tokens per question.
   - Pick examples by the shape of the program they need, not by word overlap.
   - Write each example as the question, a 2-4 line interpretation, and short helper code.
5. **Thinking:** keep it on for first drafts. Once self-hosted on vLLM, cap it at 2-4k tokens with `thinking_token_budget`.
6. **Longer term: LoRA fine-tuning of the 9B** on teacher-checked synthetic questions.
   - Expected +0.05 to +0.10 on top of the above.
   - Training needs a GPU with at least 24 GB.
   - Check Anthropic's terms before training on Claude outputs.

Not worth doing: more GEPA or rules fitted to the 23 training answer keys, and GRPO on a single 24 GB GPU.

## Cost

This round's 9B training, validation and test runs cost about $2.50 on the professor's TokenRouter key, at its rate for Qwen 3.5 9B of $0.08 / $0.13 per million input / output tokens. That brings the small-model phase to about $11. Our agent costs about $0.01 per question on the 9B.
