# Same-VM FP8 weight ABBA on the frozen configuration

## Execution record

Measured 2026-12-11 on one Standard `g2-standard-8` with one L4, `hpml-l4-zk` in
`us-east4-c` (no `g2-standard-8` was available in `us-central1`). Runner `846dbb7`,
scorer `566b929`, frozen tags as above. `EXAMPLE_RUNS` named the seven frozen Train
example runs from the private scenario repository, the same for every batch. Each launch
was primed once after boot; every batch used a fresh vLLM process; no batch was resumed
or discarded. One earlier server start used the wrong launch settings and failed before
any request was sent; it is not part of the record.

Fixed-output replay (eight frozen first requests, 512 tokens, four clients, same request
hash for both launches): BF16 38.14 output tok/s, FP8 55.36 output tok/s.

| Batch | Arm | Closeness | Active min | Client output tokens | Terminal errors | Startup KV tokens |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| A1 | BF16 | 0.63037 | 38.78 | 96,257 | 0 | 124,121 |
| B1 | FP8 weights | 0.48790 | 17.20 | 63,838 | 0 | 320,729 |
| B2 | FP8 weights | 0.44887 | 16.62 | 60,190 | 0 | 320,729 |
| A2 | BF16 | 0.61342 | 49.42 | 102,238 | 0 | 124,121 |

| Gate | A arm (mean) | B arm (mean) | Result |
| --- | ---: | ---: | --- |
| Active time at least 20% lower | 44.10 min | 16.91 min | 61.7% lower (pairs: 55.6%, 66.4%) · passed |
| Closeness drop at most 0.02 | 0.62190 | 0.46838 | −0.15351 (pairs: −0.14247, −0.16455) · failed |
| No new terminal errors | 0 | 0 | passed |

95% intervals for B minus A, from `profiling/noise_analysis.py` (within-block SD
0.0572, df 21): Closeness −0.154 (−0.272 to −0.035); active time ratio 0.386 (0.257 to
0.580). Per-question paired bootstrap over the 13 questions, arm means: −0.154 (−0.257
to −0.055); FP8 higher on 3, tied on 2, lower on 8. Exact matches: A1 2/13, all other
batches 0/13.

Client and engine output tokens matched in every batch; no KV preemptions, client
timeouts or connection errors. Median TPOT: BF16 86.5 and 86.6 ms, FP8 62.5 and 61.9 ms.
Server output throughput: BF16 41.4 and 34.5 tok/s, FP8 61.9 and 60.4 tok/s. Mean
client output per arm fell 37.5% (99,248 to 62,014). GPU utilization averaged 99% and
board power 71.5 to 71.9 W in every batch. Test was not accessed. Rows: `fp8abba-*` in
[LEDGER.csv](LEDGER.csv#L91-L94).
