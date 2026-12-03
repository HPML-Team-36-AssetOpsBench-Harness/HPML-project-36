# Wave 2C · A5 and BF16 concurrency

## Replay evidence and concurrency choice

Track 1B used the same eight Train-derived requests and 512 output tokens per
request in each arm. Exact rates and startup/queue values come from
[LEDGER.csv](LEDGER.csv). Sampled peaks come from the Train replay summaries
and agree with [WAVE2B.md](WAVE2B.md).

| Track 1B arm | Client C / server S | Output tok/s | Peak running / waiting | Queue p95 (s) | Startup KV tokens | KV preemptions |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `t1b-k0-c4` | C4/S8 | 39.556488676857334 | 4 / 3 | 9.0 | 123,624 | 0 |
| `t1b-k0-c6` | C6/S8 | 39.671319037677165 | 6 / 5 | 18.0 | 123,624 | 0 |
| `t1b-k0-c8` | C8/S8 | 57.50449144174815 | 8 / 7 | 28.0 | 123,624 | 0 |

Use **C8/S8** in the Val comparison. C6 gained 0.29% versus matched C4
and doubled queue p95. C8 gained 45.37% and used all eight slots, with a
longer queue tail. The separate four-request C4/S4 replay supplied the
36.52730600438972 tok/s comparison (+57.43%) and the 121,638 startup KV
reference. Val A1/A2 logged 124,121. Use 121,638 as a proposed measured
startup floor for both Wave 2C presets.

The replay's sum of prompt and output tokens was 98,064. At 121,638 capacity
that leaves 23,574 nominal tokens before allocator effects. Eight calls at the
A3 limit could total 258,048 tokens. Even four could total 129,024. The
replay establishes a concurrency candidate. The live workload still needs a
scheduler and preemption gate.

## A5 design and arithmetic

A3 tokenizes the rendered chat via the vLLM `/tokenize` endpoint and uses
a **32,256** total-token envelope, leaving 512 tokens below 32,768. For a
rendered prompt of length `P`, the proposed final request is
`min(6,144, 32,256 - P)`, with the experiment's configured max of 32,000.
The 4,096 minimum is a requested output allowance. Actual generation may stop
earlier.

| Rendered final prompt | Allowed output | Outcome |
| --- | ---: | --- |
| `P <= 26,112` | 6,144 | Full final cap |
| `26,113 <= P <= 28,160` | `32,256 - P` | At least 4,096 |
| `P >= 28,161` | At most 4,095 | Re-render with bounded findings before dispatch |

The per-call exploration caps total `2 × 3,072 = 6,144` generated tokens.
The writer receives both snippets and both stdout blocks, including headers
and any existing truncation markers. Each stdout limit is **4,000
characters**. Those 8,000 characters have no fixed token count. The original
completion counts also cannot be substituted for the rendered snippets'
token counts. The rest of the final chat includes the reference, guidelines,
three worked examples, schema, data description, terms, chat formatting and
attempt-specific `previous_error`. Consequently the caps alone do not prove
a worst-case fit. For the actual prompt, let B be its rendered count with
empty findings and D the measured token-count difference after adding both
findings blocks. The reserve holds exactly when D <= 28,160 - B. At
B = 20,000, for example, the allowance for both complete blocks is 8,160
tokens. Test the assembled prompt on each retry/reask and adapter format. The older Train-32 A3
artifact (historical 65K serving configuration, A3 32,256 envelope) had 27
error-free all-`stop` questions. Across their final calls the largest saved
prompt was 23,230, leaving 9,026 output tokens of A3 headroom and 4,930 prompt
tokens before the A5 reserve threshold. None of those saved exploration/final
completions exceeded the proposed phase caps (maxima 2,715 and 4,800).
This is an empirical check of
saved calls. Candidate prompt parity still requires local replay.

On Train 23 the two calls were `11,713 + 12,288` and `25,233 + 7,023`,
both `length`; no writer completion was recorded. At the same first
prompt, the A5 cap alone reduces the call's maximum total from 24,001 to
14,785. The second prompt must be recounted after salvage. Across the saved
32 questions A3 spent 203,602 client output tokens, including 19,311 on
Train 23. The 15% gate uses the fresh matched denominator.
