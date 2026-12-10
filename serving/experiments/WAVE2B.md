# Wave 2B · L4 serving

Measured on one `g2-standard-8 SPOT` NVIDIA L4 in `us-east1-c`. Every arm used vLLM 0.22.0, BF16 weights and unquantized KV, 32,768 context, GPU utilization 0.965, prefix caching disabled, and the pinned model and serving stack in [benchmark.env](../vm/benchmark.env). Each distinct launch was primed once, and measured batches used fresh processes with confirmed compile-cache hits. Runner commit `26f4dbd`. See the [experiment ledger](LEDGER.csv).

## Track 1A · Four frozen requests at C4/S4

Each request finished at 512 output tokens. Frozen digest `2b3ab204774018fe5ca3fa29c9728876ec90384e0f6a31aa339b49357b952345`. TPOT percentiles are estimates from the vLLM histogram.

| Arm | Startup KV tokens | Peak GiB | KV preemptions | TPOT p50 / p95 ms | Accepted / round | Output tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| t1a-k0-screen | 121,638 | 21.53 | 0 | 87.50 / 98.75 | — | 36.53 |
| t1a-k2-screen | 88,473 | 21.64 | 0 | 50.00 / 72.50 | 1.64 | 47.30 |
| t1a-k3-screen | 85,286 | 21.66 | 0 | 50.00 / 72.50 | 2.24 | 50.84 |
| t1a-k2-repeat | 88,473 | 21.64 | 0 | 50.00 / 72.50 | 1.65 | 48.07 |
| t1a-k3-repeat | 85,286 | 21.66 | 0 | 41.67 / 70.00 | 2.31 | 59.68 |

## Track 1B · Eight duplicated requests at S8

The eight-request workload repeats the four ordered request bodies without edits. Its separate digest is `7df6445be976270aa182b37cc4b28b81ff878320b8172efc85bb256c29a82e45`. Queue percentiles are histogram estimates. Peak running and waiting are sampled gauges. The MTP C8 arm ran once at 84,388 startup KV tokens, below the 98,100-token workload estimate. All eight requests in every arm emitted 512 tokens. The k=3 C6 and C8 arms peaked at five running requests. Increasing offered load from C6 to C8 added 1.3% throughput and raised queue p95 from 36 to 46 seconds. The fastest eight-request replay with full observed concurrency and zero preemptions was k=0 at C8 (57.50 output tok/s).

| Arm | Client C | Peak running / waiting | Startup KV tokens | Queue p95 s | KV preemptions | Output tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| t1b-k0-c4 | 4 | 4 / 3 | 123,624 | 9.00 | 0 | 39.56 |
| t1b-k0-c6 | 6 | 6 / 5 | 123,624 | 18.00 | 0 | 39.67 |
| t1b-k0-c8 | 8 | 8 / 7 | 123,624 | 28.00 | 0 | 57.50 |
| t1b-k3-c4 | 4 | 4 / 3 | 84,388 | 13.00 | 0 | 55.50 |
| t1b-k3-c6 | 6 | 5 / 4 | 84,388 | 36.00 | 0 | 60.27 |
| t1b-k3-c8 | 8 | 5 / 6 | 84,388 | 46.00 | 0 | 61.06 |

## Val-13 · Controlled MTP comparison

A used MTP off and B used k=2. All batches used C4/S4, the same frozen R0 + A3 inputs and scorer, and single-attempt transport. All 13 questions were finalized per batch. The block had zero server context or transport rejects and ran without VM preemption or resume. Local final-writer errors remain in the scores.

| Batch | Closeness | Exact | No harness error | Startup KV tokens | KV preemptions | Active s | Output tok/s | Finish reasons | Local ValueErrors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| A1 | 0.45904 | 1/13 | 12/13 | 124,121 | 0 | 2,173.7 | 40.86 | length 5, stop 36 | 1 |
| B1 | 0.39695 | 0/13 | 11/13 | 88,473 | 2 | 1,981.3 | 59.63 | length 6, stop 39 | 2 |
| B2 | 0.42054 | 0/13 | 11/13 | 88,473 | 16 | 1,819.0 | 61.26 | length 6, stop 39 | 2 |
| A2 | 0.54815 | 2/13 | 11/13 | 124,121 | 0 | 2,177.7 | 40.85 | length 4, stop 37 | 2 |

- Paired B−A Closeness was **-0.06209** for B1−A1 (W/T/L 3/2/8) and **-0.12762** for B2−A2 (W/T/L 3/5/5). Mean paired change was **-0.09485**. Repeat changes were +0.08912 for A2−A1 and +0.02359 for B2−B1. The prior bundled result was −0.03607. Both pairs favored MTP off. B2 scored higher than B1 with 16 versus 2 KV preemptions. The local ValueError column counts generic final-writer errors with zero final completions. Those failures are consistent with local A3 budget exhaustion after successful tokenization. The original exception messages are unavailable.

## Train-32 local pre-check

Ten questions used 21 responses beyond three each. Train 23 used two, so the net increase was 20. Eleven extra responses were spent on three questions that stayed at zero, and two on a question that stayed exact. One response took a saved first answer from zero to 0.8039. Another improved a positive answer. Six responses were spent across four questions with successful technical retries, including three that recovered after a truncated final response. One of those also improved after a tag reask. The saved first answer follows internal technical retries. Per-response acceptance, exception details, and intermediate scores are unavailable.

Train 23 reached the final writer after exploration, but no final completion was recorded. The writer caught `ValueError` and emitted its generic parse message. The second exploration response reached 32,256 context tokens. Oversized findings hitting the A3 preflight are consistent with the evidence. The saved error drops the original exception text. For Wave 2C, test A5's 3,072 / 3,072 / 6,144 phase caps with bounded exploration findings that carry forward only validated evidence. Drop A4 and keep legacy final retries and reasks.

Verified absence of the temporary VM, boot disk, NAT resources and snapshot at `2026-12-03T05:28:58.583294+00:00` (UTC). An expired GCP credential interrupted the first Track 1B attempt before recording its row. After reauthentication, the original VM was verified healthy, the unrecorded replay was repeated, and Val started as a new ABBA block. Private payloads and per-question outputs remain outside Git. The 19-question Test split stayed sealed.
