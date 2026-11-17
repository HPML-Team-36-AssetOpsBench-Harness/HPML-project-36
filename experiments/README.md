# Bounded Stirrup + GEPA pilot infrastructure

Integrated in PR6 together with the scoring/frozen-split work from PR4 and
the prompt injector/bound-rollout adapter from PR5. PR6 is based directly on
the PR2 experiment-evidence branch; PR4/PR5 are superseded review entries.

`gepa_one_round.py` preserves the original Stirrup source/prompt/tool contracts,
uses train 1/10/31 and validation 5/6/12, and permits one proposal and at most
12 unique scenario/prompt executions. `shared_budget.py` meters rollout and
reflection together with a $2 round / $20 cumulative limit and persistent history.
Credentials and raw run artifacts stay outside Git. No real execution is
triggered by imports or the synthetic tests.

The integrated package includes the previously reviewed nano pilot runner,
sanitized feedback, bounded reflector, history/resume tests and configurable
Qwen provider/model/pricing. Historical nano experiments have already occurred;
only the Qwen adaptation is claimed to be offline-synthetic-tested. Consolidating
the PRs launches no model requests and changes no runtime behavior.

Offline validation:

```sh
ASSETOPSBENCH_TEST_DIR=/absolute/path/to/AssetOpsBench uv run --with pytest pytest -q --ignore=scripts/experiments
```

The original source directory is used only for pinned imports and offline
scoring/tool tests, with synthetic scenario/session/client fixtures. Do not
launch the paid controller without separately authorized budget and credentials.

## Qwen configuration (offline adaptation)

`qwen-config.example.json` fixes TokenRouter's request model to
`qwen/qwen3.8-max`, matching the routed model in PR2. It intentionally has no
usable endpoint or prices: **loading the template fails** until confirmed
values are supplied. No key belongs in this JSON; unknown fields, including
`api_key`, are rejected. Keys still arrive only on stdin.

Before any paid call, confirm the HTTPS endpoint, approved returned model IDs,
input/output USD rates per million tokens, price provenance and **hard billable
token bounds** with the provider. Bounds must cover the unchanged 100k-context /
64k-output runner; do not derive them from average observed usage. Rates must
upper-bound all token classes (cached discounts are ignored), and billing must
be expressible using the standard Chat Completions `prompt_tokens` and
`completion_tokens` totals. This minimal adapter has no credit-only, unknown-price,
non-token-fee or alternative-usage-schema bypass. It does not verify commercial
prices or model weights from a name alone.

The configured endpoint/model serves both original/optimized rollout and
reflection. Every request reserves the full configured billable input/output
amount first. A request too expensive for the remaining $2 round or $20 total
cap is refused before the SDK call. Returned model IDs must match the approved
alias list. Missing/invalid usage or an unexpected model retains the full
reservation, raises, and blocks subsequent calls against that configured ledger.
Timeout/API errors also retain the reservation. Such configuration/usage errors
are not scored or exported as training feedback.

Usage may be an SDK object or mapping with standard token fields. Cached input
and reasoning output details are validated as subsets, never added again;
provided `total_tokens` must agree. The ledger records only allowlisted request
parameters, actual model and aggregate usage, not messages or credentials.

Each new ledger freezes its full API/pricing configuration. Resume rejects
configuration drift. Historical ledgers without this field remain nano ledgers
at their original prices and reservation; `previous_upper_bound` validates each
round using its own prices and counts only its own charges. Old files are not
rewritten or repriced. Prior fees, deduplication, monotone history floor and the
family controller lock remain in effect. New Qwen runs keep the existing
`gepa-one-round-` directory prefix so history includes them. Do not reset the
family ledger when changing providers or funding source.

Checkpoint reload reuses only complete, binding-validated result records,
including recorded execution failures. Any unindexed rollout stops resume
before GEPA execution or reflection; its scenario ID and failure cause are
never inferred from reflection order or token usage. Reload leaves result files
and request charges intact. An incomplete run requires review before any new
run, and its historical charges still count toward the cumulative budget.

The original Stirrup checkout, prompt, tools, execution limits and scoring were
not modified. The old `openai_train3.py` remains a historical nano-only pilot;
it is not a Qwen launcher. Offline checks use synthetic rates/responses only:

```sh
uv run --with pytest pytest -q experiments/test_qwen_config.py experiments/test_shared_budget.py experiments/test_budget_history.py
ASSETOPSBENCH_TEST_DIR=/absolute/path/to/AssetOpsBench uv run --with pytest pytest -q experiments/test_real_worker_synthetic.py
```

The second command imports the pinned runner but replaces SDK/session/tools,
scenario loader and scorer with fakes and blocks socket connections. It does
not load private scenarios, start Docker or call a model. Actual TokenRouter
compatibility, response aliases, rates and a new key remain unverified.
