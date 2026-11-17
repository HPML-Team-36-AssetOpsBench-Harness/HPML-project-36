# optimize/

Prompt optimization experiments for the AssetOpsBench harness.

Named `optimize/` rather than `gepa/` so it never shadows the `gepa` package that `dspy.GEPA` depends on.

Use train feedback for proposals and validation for selection; reserve test for
after methods are frozen. All available scenarios were previously exposed, so
test is not an untouched blind set. Disable response caching for independent
evaluation and report the actual repetitions and metric definitions.

## Stirrup prompt injection (offline prototype)

`stirrup_prompt.injected_runner_class()` constructs a subclass of the installed
AssetOpsBench `StirrupAgentRunner`. It replaces only the shared general
instruction, preserving the original finish, code and backend text. The seed is
the upstream instruction normalized for DSPy; the original whitespace suffix is
restored. Before constructing the prompt, it requires AssetOpsBench commit
`566b9296a02fee21817665933ea1e5332f1371cd`, unchanged tracked `src/`,
code-enabled Docker with 30 turns, and the original prompt SHA-256
`a2fd8bf9afb56148e2e850458f2148545b5e5c7951d6824c85dbaca5fd09b4ca`.
Mismatch fails closed. This does not modify the AssetOpsBench checkout. It does
not pin model service, Python packages, Docker image, data, or untracked files;
those need separate checks before a real experiment.

The subclass must run in the AssetOpsBench Python environment with this project
on `PYTHONPATH`. It is a prompt-injection prototype, **not a GEPA adapter or an
experiment runner**. No model or tools are invoked by constructing the class.
Before GEPA can optimize a full Stirrup rollout, an adapter must expose the
instruction as an optimizable component, execute and score the rollout, supply
feedback and verify trace capture. DSPy's GEPA normally reflects on predictor
traces; a subprocess-based Stirrup run will not automatically produce those
traces. Real-run budget enforcement, private-data handling and leak checks
remain future work; the candidate artifact helper below is an offline prototype.

Set `ASSETOPSBENCH_TEST_DIR` to the local AssetOpsBench checkout to enable the
synthetic integration tests. One test intercepts the actual `Agent` constructor;
another runs the inherited tool-construction path with fake code, handoff and
MCP providers and simulates calls. No model, real Docker, or real MCP call is
made. They check seed bytes against the upstream prompt (including the 30-turn
Docker hash), candidate injection, the fixed suffix, and DSPy normalization.
The hash verifies the prompt constructed by the checked-out source and settings,
not every historical run's saved prompt. A changed upstream prompt requires an
explicit review of this check and the frozen experiment configuration.

## Synthetic GEPA adapter test

`test_gepa_synthetic.py` runs the installed GEPA engine with a test-only custom
adapter and a deterministic Python proposer. A fake Stirrup session returns
synthetic assistant and tool messages; the upstream runner builds the actual
trajectory and `gepa_artifacts.reflective_record` extracts training feedback.
The test verifies GEPA forwards this to the proposer and injects its candidate.
GEPA can request validation traces too, so the synthetic adapter keeps them
separate from train-only reflection.

`gepa_artifacts.save_candidate` stores the instruction, baseline revision,
baseline prompt hash, configuration and instruction/full-prompt hashes in a
private file. Set `GEPA_PRIVATE_OUT_DIR` to an existing user-owned directory
with no group/other permissions, outside every Git repository; candidate files
must be direct children of that directory. Both save and load rebuild the full
prompt through the pinned Stirrup runner in the AssetOpsBench environment.
The test saves a candidate, reloads it with a fresh adapter, and checks
injection; malformed and mismatched artifacts are rejected. Hashes detect
inconsistency, not malicious tampering. Candidate files can contain private data.

No model, MCP server, Docker service or private scenario is used. This is not a
production GEPA adapter or a test of a real reflector. Budget enforcement,
scenario evaluation, leakage checks and private rollout retention remain
unimplemented. Reflection records validate IDs against the frozen train split
and contain only the scenario ID, a binary pass value, a fixed feedback message,
and aggregate tool-category counts; they omit raw questions, answers, tool
inputs and outputs. Even this minimal record is not authorized for external
sharing by itself. The caller must bind the ID to the actual rollout; the helper
cannot prove that an arbitrary result belongs to the supplied ID. A real adapter
must enforce and test that binding before using real data.

## Minimal rollout binding

`bound_rollout.run_bound(id, instruction, execute, score)` owns the order:
load the scenario by ID, execute its verbatim question, verify the returned
question, and immediately score that returned answer using the same ID. It
returns an immutable snapshot of IDs/hashes, the pass flag and tool counts.
`training_feedback()` checks train membership and derives feedback from that
snapshot; it accepts no separately supplied score or scenario ID. Timeouts, explicit execution failures and missing answers return zero-score
records. Configuration, loader, scorer and mismatch errors propagate; no paid
runner or asynchronous queue is wired here.
The callbacks remain trusted: matching question text cannot distinguish a stale
result from a different run of the same question. A future subprocess/parallel
runner must carry a run ID and check it at its boundary. The existing default
loader blocks test access. Tests replace the loader and callbacks with synthetic
objects and do not read private scenarios.

`StirrupGEPAAdapter` accepts a callback returning `BoundRollout` and exposes it
through GEPA's evaluate/reflection interface. It checks scenario ID and candidate
instruction hash, and obtains training feedback directly from the bound record.
The synthetic GEPA test now uses this class and `run_bound` together, with a
synthetic loader, fake session, synthetic scoring and deterministic proposer.
Real scenario execution is not wired yet; the callback must classify actual
process failures as RolloutExecutionError.

Metric target: the upstream scenario pass used in PR #2, rather than its
separate stripped-text exact match. The bridge now calls the same upstream
Evaluator._score_one method, including think-block cleaning and deterministic
scorer dispatch (static_json, fcc, fmea). It also returns official_score and
scorer name; GEPA's primary objective remains binary pass, not the scorer's
possibly fractional internal score. Model-based and unknown scorers fail closed.
Synthetic file-based parity tests compare against the baseline evaluator,
including metadata, wrong/empty answers and deterministic scorer overrides.
Timeout, explicit agent execution failure and missing answer each contribute
zero and stay in the denominator. Scoring/configuration errors stop evaluation
instead of silently becoming model errors. Failures have no observed tool
counts in this prototype; zero placeholders do not represent actual usage.
No historical or real scenario rescoring was performed.

## Sanitized training error categories

`run_bound` now derives optional training-only `error_categories` from the same
scored answer and tool trace. The only allowed labels are `value_mismatch`,
`output_structure_mismatch` and `code_name_error`. Ordinary static-JSON key/value
counters supply the first two; numeric-tolerance scoring instead uses the
scorer's per-value acceptance flags. Missing values receive a structure label,
not a value label. A recognized Stirrup shell result with nonzero exit status
and a `NameError` traceback in stderr supplies the third, even if the final
answer later recovered and passed. Successful exits, stdout examples and
unknown tool-result formats do not produce this code-error label. Missing
diagnostic evidence leaves the list empty. CAR, FCC and FMEA answer diagnostics
are not classified by these static-JSON counters; an empty list does not mean
the execution or answer was correct. Strict binary scoring is unchanged.

Labels are immutable, allowlisted and contain no key names, gold/model values,
raw questions, commands, tool output, exception messages or tracebacks. They
are extracted only for frozen training IDs. Validation still receives scores
but no extracted labels; attempting reflection on validation, including a
mixed batch or a caller-spoofed partition label, raises before returning a
reflective dataset. The adapter forwards these labels through the existing
feedback interface. Synthetic GEPA integration tests check this end to end;
no paid execution or test19 evaluation was used for this change.
