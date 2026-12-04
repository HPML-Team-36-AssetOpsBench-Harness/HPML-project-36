# Wave 2C · A5 and BF16 concurrency

**Recommend R0 + A3 + A5 at C4/S4** for the Wave 2 branch and the single
sealed Test sign-off after review. C8/S8 cut active time by 31.30%, but
its mean Val Closeness was 0.08395 lower than C4/S4. The promotion guide
allowed a drop of 0.020. Both settings cleared the reliability gate.

The measured Train pair used one `g2-standard-8` Standard L4 in
`us-central1-b`. Its valid control was rerun after an IAP disconnect.
The two Train rows were banked before any Val dispatch. After verifying
cleanup of the original VM, the full Val ABBA block used one
`g2-standard-16` Standard L4 in `us-central1-c`. Both stages used warm
pinned vLLM 0.22.0, BF16, 32,768 context, 0.965 utilization, MTP off,
and prefix caching off. Each measured batch used a fresh server.

## Train-32 · A5 gate passed

| Arm | Scored / no error | Closeness | Exact | Client output tokens | Length finishes | Terminal preflight errors | Active min |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A3 at C4/S4 | 32 / 28 | 0.40661 | 0/32 | 231,506 | 13 | 4 | 99.08 |
| A3 + A5 at C4/S4 | 32 / 31 | 0.46758 | 0/32 | 153,661 | 7 | 0 | 70.84 |

A5 improved paired Closeness by **0.06098** (7 wins, 18 ties, 7 losses),
reduced client output tokens by **33.63%**, and reduced active time by
28.50%. A3 recorded 12 preflight errors across its retries. A5 recorded
zero and dispatched two final-writer calls for Train 23, which had zero
writer calls under A3. A5 recorded one other terminal aggregation error.
Its six findings compactions all followed truncation, with zero
clean-stop overflows.

## Val-13 · C4/S4 versus C8/S8

| Batch | Setting | Complete | Closeness | Exact | Active min | Output tok/s | Peak running / waiting | Queue p95 s (n) | KV preemptions |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | C4/S4 | 13/13 | 0.61266 | 1/13 | 32.35 | 34.73 | 4 / 3 | 4.75 (42) | 0 |
| B1 | C8/S8 | 13/13 | 0.50815 | 0/13 | 18.75 | 59.23 | 8 / 7 | 98.00 (44) | 1 |
| B2 | C8/S8 | 13/13 | 0.52698 | 1/13 | 21.46 | 50.14 | 8 / 7 | 49.00 (44) | 3 |
| A2 | C4/S4 | 13/13 | 0.59038 | 0/13 | 26.19 | 42.84 | 4 / 3 | 2.45 (44) | 0 |

All four batches had zero preflight, context, or transport rejects.
Client and engine output totals agreed in each batch. All 13 Val
findings compactions followed truncation. Peak concurrency and queue
p95 are sampled gauges and histogram estimates, respectively.

| Two-repeat comparison | Mean Closeness | Exact across repeats | Mean active min | Normalized USD per error-free question |
| --- | ---: | ---: | ---: | ---: |
| Wave 2C C4/S4 | 0.60152 | 1/26 | 29.27 | 0.01917 |
| Wave 2C C8/S8 | 0.51757 | 1/26 | 20.11 | 0.01317 |
| Wave 2B A1/A2 at C4/S4 | 0.50360 | 3/26 | 36.26 | — |

B1−A1 and B2−A2 Closeness deltas were −0.10451 and −0.06340.
The C8 preemptions were diagnostic. The quality drop determines the
recommendation. Against Wave 2B, C4/S4 gained 0.09793 Closeness and saved
6.99 active minutes on average, with one Exact across repeats versus
three historically. C8/S8 gained 0.01397 Closeness and saved 16.15 active
minutes. Wave 2B observed one and two local final-writer ValueErrors in
its two C4 batches. The historical comparison includes run and VM
differences.

The six primary rows are in [LEDGER.csv](LEDGER.csv). Both
`est_cost_per_q` and `spot_equivalent_cost_per_q` use active time
and the historical `g2-standard-8` Spot reference of $0.510832/hour.
The ledger records actual machine type, zone and provisioning tier.
Invoice costs are unavailable.

GCP confirmed removal of both measured VMs, their boot disks, and
temporary NATs, with no snapshots remaining. Final cleanup was verified
Dec 3 at 20:43 Eastern (Dec 4 at 01:43 UTC). Val payloads and trajectories
stayed private. The 19-question Test remained sealed.

<details>
<summary>Earlier blocked attempts</summary>

| Attempt | Outcome |
| --- | --- |
| First `g2-standard-8` Spot | Warm C4/S4 reported 121,638 KV tokens. The A3 control generated 32/32 outcomes, then the scorer subprocess failed because the launcher’s `PYTHONPATH` shadowed the scorer package. The VM was cleaned up before the paired A5 run. |
| Fresh matrix after scorer fix | All 55 eligible size, tier, and zone placements failed for L4 capacity. The isolated scorer invocation passed a synthetic fixture and scored the earlier Train checkpoints offline. |
| Cooldown `g2-standard-12` Spot | Spot preempted the VM during setup. Restart recovered the same VM, but setup failed on an invalid cached CUDA wheel before inference. |
| Standard fallback | All 22 approved size and zone placements failed for capacity. |
| Fresh-disk `g2-standard-8` Spot | Pinned setup and scorer preflight passed. Warm C4/S4 again reported 121,638 KV tokens. Spot preempted the VM at 5/32 A3 checkpoints. Three same-instance restart attempts hit capacity limits. |

The offline-only A3 diagnostic scored 0.42440 Closeness and 2/32 Exact
with 220,598 client output tokens, 12 length finishes, and zero Train 23
writer calls. It is excluded from the matched results. Cleanup was
verified for the five earlier attempts.

</details>

<details>
<summary>A5 design and token arithmetic</summary>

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

</details>
