# Wave 3C · Concise writer and concurrency

**Approved execution.** Step 1 used saved private Wave 3B Train-32 responses
on `exp/l4-wave3` at `fe9292e`. Leave Wave 3B Table 1 as the final kernel
measurement. Its one-prompt probe established logit drift and greedy parity
at the measured positions. Long-run divergence, historical score drops, and
unbiasedness in expectation remain untested causal claims.

## Step 1 evidence

| Check | Saved Train-32 result |
| --- | --- |
| Writer reasoning, all 54 replies | 76,418 tokens versus 24,663 in `aggregation_code`. Reasoning p50 920, p90 3,445.3, p95 4,594.55, max 6,139. |
| Fenced or unfenced program-like reasoning | 4/54 fenced (7.4%, seven blocks). Another 3/54 had at least one unfenced code-like line. Union 7/54 (13.0%), or 5/54 (9.3%) with at least two unfenced lines. |
| `exploration_code` by finish | 53,502 tokens in 58 `stop` replies (74.4%). 18,396 tokens in six `length` replies (25.6%). |
| Length replies | Six exploration at 3,072 tokens. Three writer at 6,144. |
| Measurable sustained loop onset | A trailing 256-token window first crossed 60% repeated 8-grams and stayed there for 128 prefix endpoints in 3/9 capped replies. Onsets were 1,447 and 2,871 tokens in exploration and 1,540 in the writer, with a median of 1,540 among detections. |
| Window sensitivity | At width 512, four capped replies met the same sustained criterion. First crossing positions were 628 and 1,600 in exploration and 1,684 and 1,717 in the writer. The 628 crossing preceded the proposed 768-token online minimum. |
| Immediate online-rule replay | At width 256 and an earliest trigger at token 768, the guard would fire on 3/9 capped replies and 1/109 clean stops. Cutting the clean writer reply changed its extracted code, with 34 tokens left. |
| Sustained online-rule replay | Requiring 128 consecutive eligible endpoints hit 3/9 capped replies and 0/109 clean stops. Two of the three capped replies yielded Python on the original path and lost or changed that code under the cut. The three had 6,049 remaining tokens combined before any retry cost. |

Tokens are the pinned tokenizer's original server IDs. Quantiles use linear
interpolation across calls. Code-like lines are unfenced lines that parse as
Python assignment, call, or control statements, or match explicit pseudocode
control or action syntax. This is a lexical estimate. The repeat fraction is
`1 - unique_8grams / total_8grams` in the trailing window at a prefix endpoint.
Onset marks the first endpoint of a sustained band, while a causal guard
would wait until its last endpoint. Global repetition and local triggers
measure different things. Saved text supports cutoff replay, with retry
outcomes and net savings still unknown.

## A6 implementation

The opt-in `--a6-concise-writer` keeps the existing `ChainOfThought`
construction. `harness/label_once.py` adds this conditional immediately
after constructing `self.write_code`.

```diff
+        if a6_concise_writer:
+            signature = self.write_code.predict.signature
+            self.write_code.predict.signature = signature.with_updated_fields(
+                "reasoning", desc=CONCISE_WRITER_REASONING
+            )
```

Add the keyword-only constructor argument `a6_concise_writer: bool = False`
and the following constant.

```python
CONCISE_WRITER_REASONING = (
    "Write a schema-mapping plan in at most five brief plain-text lines. "
    "Map the question's predicates, exclusions, and grouping to the exact tag, "
    "relation, or column names in the supplied schema. "
    "No code fences, pseudocode, draft implementations, or raw wonum listings. "
    "Put all executable Python in aggregation_code."
)
```

In `harness/run.py` add the Boolean flag, require the existing A5 vLLM
label-once configuration, reject simultaneous `--program-file`, and pass the
flag through `make_program`. In `profiling/serving_bench.py` add the same
flag, require the A5 vLLM configuration, and append it to `harness_flags`
only in the enabled arm. In `instruction_hash()` append the A6 marker and
the exact resulting field description only when enabled. This makes the
enabled prompt distinguishable in checkpoints. With the flag off, verify
byte-identical rendered prompts and identical legacy fingerprints.

The edit keeps the ordered `reasoning` and `aggregation_code` names and
their string types. Both headers and the completion marker remain format
fixtures. The same signature travels through ChatAdapter and JSON fallback.
Exploration, A3 budgeting, A5 caps and compaction, retry/reask policy, and
code extraction keep their existing paths. The five-line instruction is a
prompt constraint. Measure adherence and token counts without imposing a
new parser or hard output limit.

The reliability gate compares the sum of ChatAdapter and JSON adapter parse
failures, writer Python syntax failures before salvage, and extra writer
attempts including reasks. Report the component counts. Count each event once
in its category and use the same instrumentation in both arms. Terminal
parse, budget, context, and transport outcomes are counted separately.
Gate fields must be present on all 32 scored rows in both arms.

Keep `--a6-loop-guard` out of this block. The replay permits a separate
shadow study on fresh Train captures after A6 changes the output distribution.
Any later live guard needs explicit phase-aware abort handling and evidence
that it preserves usable code and costs fewer tokens after retries.

## Measured Stage 1 · Train-32

Both arms ran at `59bdd05` on the same Standard `g2-standard-32` in
`us-central1-c`, allocated on placement 37. The VM had one L4. Before any
measured traffic, the runtime was restored to the exact Wave 3B dependency
set after a new transitive OpenTelemetry release caused a health check to
fail. Each measured engine verified a warm compilation cache and a fresh,
idle process with zero prior workload counters.

| C6/S6 arm | Startup KV | Writer output tokens | Total output tokens | Batch min | Output tok/s | KV preemptions | Scored | Exact | Closeness |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A3+A5 | 121,638 | 90,048 | 151,783 | 54.51 | 46.41 | 3 | 32/32 | 2/32 | 0.52402 |
| A3+A5+A6 | 124,121 | 27,069 | 96,821 | 33.04 | 48.84 | 0 | 32/32 | 2/32 | 0.51633 |

| Promotion gate | Observed | Outcome |
| --- | --- | --- |
| Writer tokens down ≥25% or total tokens down ≥15% | Writer −69.94%, total −36.21% | Pass |
| Zero terminal parse, budget, context, or transport failures and no more recovered events | Zero specified terminal failures in both arms. Control 2 adapter parse + 0 Python syntax + 10 writer retries. A6 0 + 0 + 12. | Pass |
| Paired mean Closeness Δ ≥−0.015 | −0.00769 over 32 pairs, with 13 wins, 7 ties and 12 losses | Pass |

Both batches had exact client/engine output-token parity and were banked
before Val started. A6 had one scored aggregation execution error, leaving
31/32 error-free runs in the candidate and 32/32 in the control. The scored
row contributes to the paired quality result. Exploration output was 61,735
tokens in the control and 69,752 with A6. Active batch time fell 39.38%.

The shadow-only repetition rule used a 256-token trailing window, a 60%
repeated 8-gram threshold, and a minimum trigger position of 768. It would
have flagged one capped exploration reply and one
capped writer reply in each arm. The original responses generated 5,113
control tokens and 5,953 A6 tokens after those positions. These counts
exclude potential retry costs and measure no applied cutoff.

## Stage 2 interruption and restart

The initial A1 passed warm startup at 124,121 KV tokens. The client Mac
slept during the batch, and the IAP connection broke. Twelve questions
finished without error. The remaining question had a terminal transport
exception after four model calls. Engine token coverage was incomplete.
The ledger banks this attempt as diagnostic and excludes it from the
Val contrasts. The Train gate was already banked. The original VM, boot
disk and NAT were removed before launching a replacement for the full
ordered Val block.

The first replacement placement cycle stopped after four submissions when
the host slept again and gcloud lost its connection. No replacement VM was
retained. The next attempt acquired a Standard `g2-standard-16` in
`us-central1-a`. A1, B1 and C1 met all batch criteria. C2 had a terminal
transport exception and a separate aggregation execution error. The
controller stopped that block and removed the VM before B2 and A2.

| Interrupted block row | Error-free | Client output tokens | Token parity | Closeness | Status |
| --- | ---: | ---: | --- | ---: | --- |
| A1 | 13/13 | 60,313 | Exact | 0.54139 | Banked |
| B1 | 13/13 | 75,976 | Exact | 0.66585 | Banked |
| C1 | 13/13 | 41,978 | Exact | 0.44638 | Banked |
| C2 | 11/13 | 38,513 | Exact | 0.51519 | Invalid batch |

The interrupted block was excluded from the paired repeats. The restart
preserved the six-batch order and banked each result independently. A
scored invalid batch no longer causes the controller to skip subsequent
batches on a healthy VM. Val acceptance still applies to every batch.

The restart ran on Standard `g2-standard-8` in `us-central1-c`. It banked
four accepted batches before B2 stopped during generation. B2 left nine
question checkpoints and no scored batch. The existing IAP tunnel reported
connection refusals from the serving port. GCP required interactive
reauthentication when the controller tried to inspect the instance, which
also blocked automated cleanup. A2 was never dispatched. This incomplete
block cannot establish the two-repeat Val comparison.

After reauthentication on December 6, cleanup finished. Independent GCP
inventory queries returned zero Wave 3C instances, disks, snapshots,
routers, and NATs before the next VM was requested.

| Restart row | Startup KV | Writer tokens | Client output tokens | Batch min | Output tok/s | KV preemptions | Error-free | Closeness |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 121,638 | 45,669 | 76,574 | 34.63 | 36.85 | 0 | 13/13 | 0.53425 |
| B1 | 124,121 | 38,223 | 65,568 | 28.94 | 37.76 | 0 | 13/13 | 0.55953 |
| C1 | 124,121 | 14,129 | 44,296 | 20.72 | 35.64 | 0 | 13/13 | 0.48808 |
| C2 | 124,121 | 7,468 | 41,246 | 15.50 | 44.35 | 0 | 13/13 | 0.52691 |
| B2 | 124,121 | — | — | — | — | — | — | — |

Every accepted row had exact client/engine output-token parity and zero
terminal rejects. Any contrast from these rows is exploratory until a
complete block has passed acceptance on one VM.

## Measured Stage 2 · Val-13

All six batches ran in the planned order on one Standard `g2-standard-12`
in `us-central1-c` with one L4. The placement succeeded on submission 15.
The package set matched Stage 1 exactly. The initial cold process exposed
71,990 KV tokens and received no benchmark traffic. Each measured process
passed the warm-cache and minimum KV checks before dispatch.

| Batch | Startup KV | Writer tokens | Client and engine output tokens | Active min | Output tok/s | KV preemptions | Error-free | Exact | Closeness |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 121,638 | 25,878 | 60,376 | 22.84 | 44.06 | 0 | 13/13 | 0/13 | 0.50415 |
| B1 | 124,121 | 29,259 | 62,454 | 20.45 | 50.89 | 0 | 12/13 | 0/13 | 0.56413 |
| C1 | 124,121 | 4,391 | 35,370 | 13.42 | 43.92 | 0 | 11/13 | 0/13 | 0.42957 |
| C2 | 124,121 | 7,021 | 35,071 | 11.47 | 50.96 | 0 | 13/13 | 1/13 | 0.58351 |
| B2 | 124,121 | 32,455 | 56,329 | 22.15 | 42.38 | 0 | 13/13 | 1/13 | 0.45676 |
| A2 | 124,121 | 31,670 | 64,300 | 30.63 | 34.98 | 0 | 13/13 | 1/13 | 0.64992 |

Every batch produced 13 scores and reconciled token totals exactly. B1
had one aggregation `TypeError`. C1 had two terminal connection errors.
The block failed the requirement for 13/13 error-free completions and zero
terminal rejects in every batch. The scored failures contribute to the
descriptive means below. None of the six batches was rerun or replaced.

| Arm | Mean output tokens | Mean active min | Mean output tok/s | Mean Closeness |
| --- | ---: | ---: | ---: | ---: |
| A · A3+A5 C4/S4 | 62,338 | 26.74 | 39.52 | 0.57703 |
| B · A3+A5 C6/S6 | 59,392 | 21.30 | 46.64 | 0.51045 |
| C · A3+A5+A6 C6/S6 | 35,220 | 12.45 | 47.44 | 0.50654 |

| Contrast | Output tokens | Active time | Output throughput | Paired Closeness Δ | Wins / ties / losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| B−A · concurrency | −4.73% | −20.32% | +18.00% | −0.06659 | 9 / 8 / 9 |
| C−B · A6 | −40.70% | −41.57% | +1.72% | −0.00391 | 8 / 10 / 8 |

Contrasts pair questions by mirrored repeat and cover 26 differences each.
B−A Closeness was +0.05998 in repeat 1 and −0.19316 in repeat 2. C−B was
−0.13456 and +0.12675. A6's token reduction carried over to Val, while
the reliability failures and repeat-to-repeat score swings leave both
promotion decisions unconfirmed.

All six rows were banked locally and appended to the ledger. Cleanup and
independent GCP inventory queries verified zero Wave 3C VMs, disks,
snapshots, routers, or NATs at the end of the run.
