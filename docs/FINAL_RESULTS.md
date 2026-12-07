# AssetOpsBench final results

We optimized the full AssetOpsBench workload for Qwen 3.5 9B on one L4, using Closeness, active batch time, and terminal errors to judge each change. The cumulative ablation tests how much work the agent generates. The serving comparisons test how quickly and reliably the GPU handles that work. Together they support **per-call context budgeting, phase-specific caps, and findings compaction at four clients and four vLLM sequence slots**, which scored **0.5472 Closeness** with **19/19 error-free questions** at frozen Test sign-off.

## 1. How much output should the agent generate?

We evaluated four cumulative configurations on the same 13 validation questions. Each row keeps the harness changes from the row above it. The baseline is the label-once agent with Qwen thinking off and temperature set to zero.

| Configuration | Change from previous row | Batches | Mean Closeness (batch range) | Mean active min (batch range) |
| --- | --- | ---: | ---: | ---: |
| Label-once baseline | Use the existing exploration and code-writing workflow | 1 | 0.50608 | 103.62 |
| Per-call context budget | Fit each rendered request inside a 32,256-token envelope | 1 | 0.51633 | 33.62 |
| **Phase caps and findings compaction** | Set separate generation limits for exploration and writing. Compact oversized exploration findings before the final call. | **6** | **0.58561** (0.50415–0.64992) | **28.41** (22.84–32.35) |
| Phase caps and compaction with a concise writer | Ask the writer for a brief schema-mapping plan in its existing reasoning field | 4 | 0.53231 (0.47552–0.55475) | 22.75 (15.98–32.21) |

![Val-13 cumulative optimization, from the label-once baseline through per-call budgeting, phase caps and findings compaction, and the concise writer.](figures/val_ablation_path.png)

Where a configuration has repeats, open circles show individual batches and vertical bars span their observed range. Filled circles show configuration means. The phase-caps configuration includes two batches each from the sign-off selection, scheduling, and writer comparisons. The concise-writer configuration includes two scheduling batches and two matched writer batches. All ten use the same Val-13 cohort, one L4 per batch, four clients, four sequence slots, warm 32K BF16, and multi-token prediction (MTP) and prefix caching off. A block qualifies when every scheduled batch reaches scoring. Scored task errors contribute zeros. The pooled means describe the observed configurations across run blocks. The baseline and per-call context budget each use one 65K BF16 batch with four clients and 16 sequence slots. [Figure PDF](figures/val_ablation_path.pdf) · [Baseline timings](../serving/RESULTS.md#val-serving-and-cost) · [Sign-off selection](../serving/experiments/WAVE2C.md#val-13--c4s4-versus-c8s8) · [Phase-caps scheduling block](../serving/experiments/WAVE3C.md#measured-stage-2--val-13) · [Concise-writer scheduling block](../serving/experiments/WAVE3D.md#val-13-2--2-matrix) · [Writer ABBA batches](results/a6-c4-val-abba.csv)

### Matched tests of each output control

| Change | Comparison | Client output | Closeness |
| --- | --- | ---: | ---: |
| Add per-call context budgeting | Train-32, same 65K BF16 preset | 337,436 → 203,602 | 0.38733 → 0.53431 |
| Add phase caps and findings compaction | Train-32, same VM, four clients and four slots | 231,506 → 153,661 | +0.06098 paired |
| Add the concise writer | Train-32, same VM, six clients and six slots | 151,783 → 96,821 | −0.00769 paired |
| Add the concise writer | Val-13, same VM, four clients and four slots, ABBA | 75,519.5 → 57,704.5 mean | −0.06665 paired |

The Train-32 screens establish that output budgets remove substantial generated work. In the matched four-client Val comparison, the concise writer's **23.6%** output reduction translated to **4.85%** less active time. It took 22.8% longer in one pair and 27.4% less time in the other. The **−0.06665** quality change and one new terminal error also missed the prespecified gates. We kept the phase caps and findings compaction configuration for the final system. [Per-call budget Train results](../serving/RESULTS.md#32-question-train-ablation) · [Phase-caps Train gate](../serving/experiments/WAVE2C.md#train-32--a5-gate-passed) · [Concise-writer Train gate](../serving/experiments/WAVE3C.md#measured-stage-1--train-32)

| Val-13 batch | Configuration | Active min | Closeness | Output tokens | Terminal errors |
| --- | --- | ---: | ---: | ---: | ---: |
| Control 1 | Phase caps and compaction | 26.22 | 0.55274 | 67,322 | 0 |
| Candidate 1 | Phase caps and compaction with a concise writer | 32.21 | 0.47552 | 60,328 | 1 |
| Candidate 2 | Phase caps and compaction with a concise writer | 23.42 | 0.54774 | 55,081 | 0 |
| Control 2 | Phase caps and compaction | 32.24 | 0.60381 | 83,717 | 0 |
| **Control mean** | | **29.23** | **0.57827** | **75,519.5** | **0 total** |
| **Candidate mean** | | **27.81** | **0.51163** | **57,704.5** | **1 total** |

The four batches used the same pinned BF16 32K stack, VM, input fingerprints, and scorer, with four clients and four sequence slots. Each started from a fresh vLLM process with a warm compile cache. All batches scored 13/13, reconciled client and engine output tokens exactly, and recorded zero KV preemptions. The first concise-writer batch had one aggregation execution error that contributed a zero. The two repeats changed Closeness by −0.07722 and −0.05607, with the same 13 questions paired in each repeat. The candidate missed all three predeclared gates: at least 20% less active time, a Closeness drop of at most 0.02, and zero new terminal errors. The concise-writer candidate was evaluated on Train and Val. [Follow-up batch aggregates](results/a6-c4-val-abba.csv)

### Why target the writer?

**DSPy writer output.** The model ran with thinking off, but DSPy `ChainOfThought` still requested a textual `reasoning` field. The instrumented Train batch attributed 76,418 of 102,145 writer tokens (74.8%) to that field. A completion-marker cutoff would have saved 108 tokens across the entire batch. The field-level measurement motivated the concise writer's shorter schema-mapping instruction. [Train output anatomy and cutoff replay](../serving/experiments/WAVE3B.md#train-32-anatomy-and-cutoff-replay) · [Concise-writer Train gate](../serving/experiments/WAVE3C.md#measured-stage-1--train-32)

| Cumulative budget | Train-32 client output tokens | Evidence |
| --- | ---: | --- |
| Label-once baseline | 337,436 | BF16 Train control |
| Per-call context budget | 203,602 | Same Train comparison |
| Phase caps and findings compaction | 153,661 | Matched test with four clients and four slots |
| Phase caps and compaction with a concise writer | 96,821 | Matched test with six clients and six slots |

The endpoints show a 71.3% observed output reduction across historical configurations. The matched baselines for each intervention are listed above. [Baseline and per-call budget](../serving/RESULTS.md#32-question-train-ablation) · [Phase-caps Train gate](../serving/experiments/WAVE2C.md#train-32--a5-gate-passed) · [Concise-writer Train gate](../serving/experiments/WAVE3C.md#measured-stage-1--train-32)

![Train-32 output tokens drop across the cumulative budgets. In a separate instrumented phase-caps batch, writer reasoning accounts for 74.8% of writer output.](figures/token_waterfall.png)

The left panel combines the recorded Train-32 budget stages. The right panel uses an independent instrumented phase-caps batch. [Vector PDF](figures/token_waterfall.pdf) · [Writer field audit](../serving/experiments/WAVE3B.md#train-32-anatomy-and-cutoff-replay)

## 2. Which serving settings preserve end-to-end quality?

Fixed-output replay measures serving throughput at a fixed workload size. The full agent also changes the amount of generated work and its downstream accuracy. We used full-batch quality and time to decide whether to adopt a serving setting.

### Concurrency and the time–quality trade-off

With phase caps and compaction held fixed, raising client concurrency and sequence slots from four to eight reduced mean Val time from 29.27 to 20.11 minutes and Closeness from 0.60152 to 0.51757. The two eight-client batches had one and three KV preemptions, while both four-client batches had zero. The measurements establish the trade-off at these settings. They leave the contribution of preemption unresolved. [Phase-caps concurrency comparison](../serving/experiments/WAVE2C.md#val-13--c4s4-versus-c8s8)

All arms include per-call context budgeting, phase caps, and findings compaction and use BF16 at 32K with MTP and prefix caching off. Each cell averages two repeats. All scored questions contribute to Closeness, including aggregation failures scored as zero. Active compute is normalized to the historical baseline Spot reference of $0.510832/h, divided by all 13 scored questions. The sign-off Test estimate instead uses the recorded Standard VM rate and error-free denominator, which was 19/19.

| Clients / slots | Writer | Mean output tokens | Mean active min | Mean output tok/s | Mean Closeness | Normalized USD/q |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4 / 4 | Standard | 62,338.0 | 26.74 | 39.52 | 0.57703 | $0.0175 |
| 4 / 4 | Concise | 39,404.5 | 17.68 | 37.29 | 0.55299 | $0.0116 |
| 6 / 6 | Standard | 59,391.5 | 21.30 | 46.64 | 0.51045 | $0.0140 |
| 6 / 6 | Concise | 38,921.5 | 13.87 | 46.70 | 0.50627 | $0.0091 |

With the concise writer held fixed on the same L4, raising clients and slots from four to six saved 3.81 minutes and reduced Closeness by 0.04672. The cross-writer cells in this matrix span different VMs. Section 1 gives the matched writer effect at four clients and slots. The four-client concise-writer run retained higher Closeness, and six clients gave the shortest mean time in that block. Relative to the baseline batch, the 17.68- and 13.87-minute observations correspond to 5.86× and 7.47× speedups. [Standard writer repeats](../serving/experiments/WAVE3C.md#measured-stage-2--val-13) · [Concise writer scheduling comparison](../serving/experiments/WAVE3D.md)

![Val-13 mean Closeness versus active minutes and normalized compute cost. The measured points span 103.6 to 13.9 minutes.](figures/val_pareto_frontier.png)

The dashed line connects the non-dominated points among the selected comparisons. An earlier comparison of the concise writer at six clients and six slots averaged 12.45 min and 0.50654 Closeness and missed the reliability gate, with two terminal errors in one repeat. The matrix and figure use the concise-writer scheduling comparison that cleared the reliability gate. The baseline, context budget, and two earlier phase-caps configurations provide context for the four matrix cells. The figure shows those operating-point comparisons. The matched writer ABBA is included in the cumulative figure in Section 1. Time measures active batch wall-clock. Normalized cost excludes startup, storage, networking, credits and billing adjustments. [Vector PDF](figures/val_pareto_frontier.pdf) · [Baseline timing and cost](../serving/RESULTS.md#val-serving-and-cost) · [Wave 2C Val batches](../serving/experiments/WAVE2C.md#val-13--c4s4-versus-c8s8)

### Why replay gains did not carry over

| Lever | Observation | Interpretation |
| --- | --- | --- |
| Prefix caching | In the four-client BF16 Val pilot, cold prefix caching reduced median time to first token from 5.83 to 3.69 s. Engine output rose from 50,876 to 157,382 tokens and batch time rose from 1,311.7 to 3,670.4 s (2.80×). | The enabled batch generated substantially more work. Client-reported tokens also rose, from 44,147 to 66,580, with a different magnitude. The measurements describe one paired workload. |
| FP8 weights | In the four-client Train pilot with prefix caching, online FP8 lowered mean time per output token from 80.1 to 52.3 ms while Closeness fell from 0.5071 to 0.3794 and the batch grew from 945.3 to 1,147.9 s. | The quality degradation was observed in one pair. Client and engine output meters disagreed for FP8. A later selective FP8 replay reached 54.62 tok/s versus 54.22 for warm BF16 MTP and failed the zero-admission-stall gate before Train evaluation. |
| MTP | With four fixed-length requests, MTP reached 48.07 tok/s with two draft tokens and 59.68 with three, versus 36.53 with MTP off. With eight requests it reached **61.06 tok/s** with three draft tokens, versus 57.50 off. In the full Val workflow at four clients and four slots, two draft tokens reduced mean paired Closeness by **0.09485**. | Fixed-output replay isolates serving speed. End-to-end quality also reflects the generated program, failures and scheduling. Both ABBA pairs favored MTP off. |

Sources for the historical pilots and controlled serving comparisons. [Prefix caching](../serving/RESULTS.md#paired-validation) · [FP8 pilot](../serving/RESULTS.md#decode-ablations-at-four-clients) · [MTP replay and ABBA](../serving/experiments/WAVE2B.md)

![Fixed-length replay throughput increases with MTP while the two k=2 Val-13 ABBA pairs show negative Closeness deltas.](figures/replay_vs_e2e_gap.png)

Each replay marker is one batch. The eight-client replay compares MTP off and three draft tokens at eight server slots. The k=3 batch reached five running requests versus eight with MTP off. The quality panel pairs the two-draft setting with MTP off. The two Closeness differences were −0.06209 and −0.12762. [Vector PDF](figures/replay_vs_e2e_gap.pdf) · [Replay and quality protocol](../serving/experiments/WAVE2B.md)

**Qwen 3.5 Gated DeltaNet (GDN) logit drift.** The four-path probe compared packed MTP-off decode, generic MTP-off decode, width-three verification (k=2) and width-four verification (k=3). Relative to packed k=0, maximum absolute logit drift was 0.544–0.750 with MTP verification and 0.219 for the MTP-off mixed-prefill and controlled preemption/replay cases. The probe measured zero top-1 token flips on its short Train prompt. It establishes numerical drift under speculative verification and gives a plausible mechanism to investigate. The cause of the end-to-end ABBA drop remains unresolved. [Numerical equivalence probe](../serving/experiments/WAVE3B.md#numerical-equivalence-and-override-gate)

## 3. Frozen Test and hosted context

The Test configuration combined **per-call context budgeting, phase caps, and findings compaction at four clients and four sequence slots**. It scored **0.5472 Closeness on Test-19** in **35.41 active minutes**. All 19 questions finished without a harness error, including 2 exact matches. Estimated active compute was **$0.0265 per question** at the recorded Standard VM rate. [Single-L4 sign-off](../serving/RESULTS.md#single-l4-test-sign-off)

Closeness is the mean per-question score reported by the project scorer. All-19 is the primary Test cohort. The 12-question non-kind-B subset omits questions whose reference counts the team judged irreproducible from the question wording. Each column identifies its own cohort and protocol.

| System | Model and protocol | Val-13 | Test all-19 | Test non-kind-B | Active time | Cost per question |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Stirrup | Claude Opus 5, mentor baseline | 0.577 | 0.374 | 0.409 | — | — |
| Stirrup | Claude Sonnet 5, mentor baseline | 0.403 | 0.458 | 0.520 | — | — |
| Stirrup | Qwen 3.5 9B, thinking off | 0.217 | 0.234 | 0.258 | — | — |
| Hosted agent | Claude Sonnet 5, label-once | 0.581 | 0.585 | 0.680 | — | — |
| Hosted agent | Qwen 3.5 9B, thinking on, all small-model fixes | 0.421 | 0.433 | 0.533 | — | — |
| **Single-L4 frozen champion** | Qwen 3.5 9B, thinking off, phase caps and compaction, 4 clients and 4 slots, `40f45ad` | 0.60152 | **0.5472** | **0.6073** | **35.41 min** (Test) | **$0.0265** (Test estimate) |

The hosted agent values average two runs per question. The Sonnet Val value uses the scheme-examples setup before the final tag check. The hosted Qwen used Sonnet's reusable labels. Stirrup baselines use one run per question. On Val and Test combined, the hosted Sonnet agent scored 0.583 versus 0.436 for Stirrup Sonnet, and the hosted Qwen agent scored 0.428 versus 0.227 for Stirrup Qwen. The hosted history includes multiple Qwen configurations evaluated on Test. [Hosted results overview](results-overview.md) · [Earlier Qwen protocol](results-2026-11-18-qwen-small-model.md) · [Hosted Qwen final protocol](small-model-improvements-2026-11-18.md)

The frozen L4 Val value averages the two phase-caps batches used to select the Test configuration. Hosted Qwen and L4 results differ in thinking mode, deployment, and run protocol, so cross-phase differences are descriptive. [Historical comparison](../serving/RESULTS.md#historical-test-comparisons)

### Agent workflow ablations

**Label once and reuse.** The hosted agent labels 1,076 maintenance notes once with Sonnet 5 and reuses those tags for question answering. Its label-once program explores the labeled records, then writes executable aggregation code. The earlier Qwen setup scored 0.346 on the combined 32 questions with Sonnet tags and 0.261 with Qwen's own tags. The final hosted Qwen headline therefore measures a small answering model using a shared, stronger labeler. [Hosted overview](results-overview.md) · [Tag-source comparison](results-2026-11-18-qwen-small-model.md)

**Guidelines and terminology.** MaintIE guidelines tell the writer what the labels mean. The term report shows which terms the tagged data actually contains. With scheme examples enabled, removing the guidelines or term report reduced Sonnet's Train Closeness from 0.694 to 0.637 or 0.636, respectively. Applying unambiguous class examples from the public MaintIE scheme raised Val Closeness from 0.500 to 0.581. The separately tested majority-vote term dictionary improved label consistency, but its Val result was 0.491 versus 0.500 without it. [Term dictionary](results-2026-11-15-step1.md) · [Guidelines and scheme ablations](results-2026-11-15-step2.md)

**Show the small model the rows its code will receive.** The writer previously saw compact forms such as `[text, class]` or `a -type-> b`, which encouraged code to parse relations as text. Exact row samples show the real dictionaries received by `aggregate(rows)`. Worked Train examples demonstrate the workflow, literal checks repair unique matches such as `repair` to `Repair`, and schema helpers report invalid names and handle class hierarchy. In the cumulative Train-23 ablation, adding exact samples after worked examples moved Closeness from 0.369 to 0.486 and reduced runs that counted zero rows from 9/23 to 6/23. The full stack scored 0.529 on Train and 0.421 on Val. [Small-model ablations](small-model-improvements-2026-11-18.md#results)

**Generic review, voting and GEPA.** A generic review-and-repair pass lowered Train Closeness from 0.665 after the tag check to 0.648 after review. Agreement voting in that study lowered the held-out Val check from 0.573 to 0.560. GEPA term edits gained 0.001 in leave-one-out Train evaluation, and GEPA counting rules gained 0.08 on the training questions used to learn them while Sonnet Val moved from 0.581 to 0.566. The final workflow kept checks that target concrete failures, including invalid answer keys, tag choices and literal mismatches. [GEPA experiments](results-2026-11-15-step2.md#what-each-piece-did) · [Review and voting experiments](results-2026-11-15-step3.md)

## 4. Reproducibility and artifact index

The aggregate serving ledger contains 74 rows at frozen branch base `3af79b3fc08398c5e5ab5a8b5822d89636f3928b`. The entry IDs below are exact. SHA prefixes in the index identify unique commits. Hosted results and early serving pilots predate this ledger. Their source reports or metrics tables and evidence commits are listed where run SHAs are unavailable. The Test headline uses published aggregate results. For the six historical C4/S4 batches, the ledger records Standard G2 VM sizes 8, 12, and 16, each with one L4. The writer ABBA contributes its four batch rows from the tracked aggregate CSV.

- [Serving ledger](../serving/experiments/LEDGER.csv) · [Serving measurement archive](../serving/RESULTS.md) · [Data exposure log](exposure-log.md)
- [Figure builder](figures/build_plots.py) · [Overleaf booktabs tables](tables/tables.tex). Run `uv run --no-project --script docs/figures/build_plots.py` from the repo root to regenerate the four figures in PNG and PDF. The builder reads batch values from the aggregate ledger and the C4/S4 writer ABBA CSV. It reads the writer-field split from the tracked Wave 3B table.

| Result block | Exact run IDs or historical evidence | Run SHA or evidence revision | Archived report |
| --- | --- | --- | --- |
| Hosted headline and thinking protocol | Historical aggregate reports | `dfe9528`, `7dd8206`, `9f69317`, `ef61760` (reports) | [Overview](results-overview.md) · [Sonnet](results-2026-11-15-final-test.md) · [Qwen protocols](results-2026-11-18-qwen-small-model.md) · [Qwen full stack](small-model-improvements-2026-11-18.md) |
| Hosted workflow ablations | Historical aggregate reports | `bb8f090`, `9eef956`, `831cead`, `ef61760` (reports) | [Label-once and dictionary](results-2026-11-15-step1.md) · [Scheme and GEPA](results-2026-11-15-step2.md) · [Review and voting](results-2026-11-15-step3.md) · [Small-model options](small-model-improvements-2026-11-18.md) |
| Same-VM C4/S4 writer ABBA | Four batch IDs in the [follow-up aggregate CSV](results/a6-c4-val-abba.csv) | `0ec9a71` (runner), `566b929` (scorer) | [Writer comparison](#matched-tests-of-each-output-control) |
| Frozen L4 Test | [`l4-signoff-20261204t041724z-test`](../serving/experiments/LEDGER.csv#L41) | `40f45ad2b0224418c7844a78dda44986a727a355` | [Sign-off record](../serving/experiments/TEST_SIGNOFF.md#execution-record) · [Non-kind-B comparison](../serving/RESULTS.md#historical-test-comparisons) |
| Train baseline and context budget | `phase2a-l4-pyjECc-r0` and `phase2a-l4-pyjECc-a3` ([rows](../serving/experiments/LEDGER.csv#L8-L9)) | `9a37d4c` | [Train ablation](../serving/RESULTS.md#32-question-train-ablation) |
| Train phase-caps gate | `wave2c-20261203t183514z-train-a3-restart` and `wave2c-20261203t183514z-train-a5-restart` ([rows](../serving/experiments/LEDGER.csv#L35-L36)) | `bcea7dd` | [WAVE2C](../serving/experiments/WAVE2C.md#train-32--a5-gate-passed) |
| Train concise-writer gate | `wave3c-gpu-12041818-bbyk-train-control` and `wave3c-gpu-12041818-bbyk-train-a6` ([rows](../serving/experiments/LEDGER.csv#L54-L55)) | `59bdd05` | [WAVE3C](../serving/experiments/WAVE3C.md#measured-stage-1--train-32) |
| Val baseline and context budget | `phase3-20261202t200304z-r0` and `phase3-20261202t200304z-r0-a3` ([rows](../serving/experiments/LEDGER.csv#L17-L18)) | `f3cebbb` |  · [Val metrics](../serving/RESULTS.md#val-serving-and-cost) |
| Wave 2C Val reference and C8 comparison | `wave2c-20261203t223943z-val-a1`, `wave2c-20261203t223943z-val-b1`, `wave2c-20261203t223943z-val-b2`, `wave2c-20261203t223943z-val-a2` ([rows](../serving/experiments/LEDGER.csv#L37-L40)) | `bcea7dd` | [WAVE2C](../serving/experiments/WAVE2C.md#val-13--c4s4-versus-c8s8) |
| Val standard writer at four and six clients | `wave3c-gpu-1206val-g5bb-val-a1`, `wave3c-gpu-1206val-g5bb-val-a2`, `wave3c-gpu-1206val-g5bb-val-b1`, `wave3c-gpu-1206val-g5bb-val-b2` ([block](../serving/experiments/LEDGER.csv#L66-L71)) | `4489fd9` | [WAVE3C](../serving/experiments/WAVE3C.md#measured-stage-2--val-13) |
| Val concise writer at four and six clients | `wave3d-gpu-1206-wpo1-val-d1`, `wave3d-gpu-1206-wpo1-val-d2`, `wave3d-gpu-1206-wpo1-val-c1`, `wave3d-gpu-1206-wpo1-val-c2` ([rows](../serving/experiments/LEDGER.csv#L72-L75)) | `a307535` | [WAVE3D](../serving/experiments/WAVE3D.md#val-13-2--2-matrix) |
| Prefix-cache pilot | `val-bf16-base-c4-frozen-v1` and `val-bf16-prefix-cold-c4-frozen-v2` ([historical CSV](../serving/validation-metrics.csv)) | `70458d7` (metrics) | [Paired validation](../serving/RESULTS.md#paired-validation) |
| FP8 weight pilot | `train-bf16-prefix-cold-c4-frozen-v1` and `train-fp8-prefix-cold-c4-frozen-v1` ([historical CSV](../serving/train-metrics.csv)) | `70458d7` (metrics) | [Decode ablations](../serving/RESULTS.md#decode-ablations-at-four-clients) |
| Selective FP8 replay | `phase2b-l4-27qUMq-mtp2-c4-s4-warm` and `phase2b-l4-27qUMq-fp8-mtp2-c4-s4` ([rows](../serving/experiments/LEDGER.csv#L15-L16)) | `c8a87f8` | [PHASE2B measured results](../serving/experiments/PHASE2B.md#measured-results--december-2-2026) |
| MTP Track 1 replay | `wave2b-20261203t01421796262168z-y279-t1a-k0-screen`, `wave2b-20261203t01421796262168z-y279-t1a-k2-screen`, `wave2b-20261203t01421796262168z-y279-t1a-k3-screen`, `wave2b-20261203t01421796262168z-y279-t1a-k2-repeat`, `wave2b-20261203t01421796262168z-y279-t1a-k3-repeat` ([rows](../serving/experiments/LEDGER.csv#L20-L24)); `wave2b-20261203t01421796262168z-y279-t1b-k0-c8`, `wave2b-20261203t01421796262168z-y279-t1b-k3-c8` ([off](../serving/experiments/LEDGER.csv#L27), [k=3](../serving/experiments/LEDGER.csv#L30)) | `26f4dbd` | [WAVE2B replay](../serving/experiments/WAVE2B.md#track-1a--four-frozen-requests-at-c4s4) |
| MTP Track 2 ABBA | `wave2b-20261203t01421796262168z-y279-a1`, `wave2b-20261203t01421796262168z-y279-b1`, `wave2b-20261203t01421796262168z-y279-b2`, `wave2b-20261203t01421796262168z-y279-a2` ([rows](../serving/experiments/LEDGER.csv#L31-L34)) | `26f4dbd` | [WAVE2B Val ABBA](../serving/experiments/WAVE2B.md#val-13--controlled-mtp-comparison) |
| GDN probe and DSPy field anatomy | `wave3b-20261204-gdn-probe` and `wave3b-20261204-train-c4-anatomy` ([rows](../serving/experiments/LEDGER.csv#L46-L47)) | `f5a1efc` (runner), `fe9292e` (measurements) | [WAVE3B](../serving/experiments/WAVE3B.md) |
