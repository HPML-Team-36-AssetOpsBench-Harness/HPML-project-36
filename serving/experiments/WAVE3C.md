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

## A6 implementation proposal

Add opt-in `--a6-concise-writer` only. In `harness/label_once.py`, keep
the current `ChainOfThought` construction in both branches. Append this
conditional immediately after constructing `self.write_code`.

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
