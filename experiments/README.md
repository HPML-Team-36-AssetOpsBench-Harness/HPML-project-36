# Bounded Stirrup + GEPA pilot infrastructure

Prerequisite for the separate Qwen API adaptation. Built on PR5's offline
prompt injector, scoring bridge, frozen split and bound-rollout adapter.

`gepa_one_round.py` preserves the original Stirrup source/prompt/tool contracts,
uses train 1/10/31 and validation 5/6/12, and permits one proposal and at most
12 unique scenario/prompt executions. `shared_budget.py` meters rollout and
reflection together with a $2 round / $20 cumulative limit and persistent history.
Credentials and raw run artifacts stay outside Git. No real execution is
triggered by imports or the synthetic tests.

This prerequisite records the previously reviewed nano-only runner, sanitized
feedback, bounded reflector and history/resume tests. The follow-up Qwen PR
changes provider/model/pricing configuration independently. Historical nano
experiments have already occurred; this commit does not claim all infrastructure
was exercised only with synthetic inputs. No new inference is run to publish it.

Offline validation:

```sh
ASSETOPSBENCH_TEST_DIR=/absolute/path/to/AssetOpsBench uv run --with pytest pytest -q --ignore=scripts/experiments
```

The original source directory is used only for pinned imports and offline
scoring/tool tests, with synthetic scenario/session/client fixtures. Do not
launch the paid controller without separately authorized budget and credentials.
