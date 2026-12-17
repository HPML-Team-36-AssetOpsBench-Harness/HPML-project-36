# Single-L4 Test baseline

## Execution record

Measured 2026-12-12 UTC on `hpml-l4-zk` (Standard `g2-standard-8`, one L4, `us-east4-c`,
project `hpml-515522`) with scorer `566b929`. The cost
estimate uses the `us-east4` on-demand rate of $0.8508/h.

The Train smoke `testbase-r0-train` finished 2/2 error-free in 6.34 active min, with
7,000 output tokens on both meters and no client timeouts, connection errors or
preflight errors. The Test run `testbase-r0-test` used one dispatch from 02:27:56 to
04:29:25 UTC, with no retry. Its fresh process reported 126,464 startup KV tokens.

| Test-19 run | Server | VM zone | Closeness | Exact | No error | Active min | Est. USD per error-free question |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Label-once baseline (`testbase-r0-test`) | 65K, 16 slots | `us-east4-c` | 0.31783 | 0/19 | 11/19 | 121.44 | $0.15655 |
| Frozen R0 + A3 + A5 ([sign-off](TEST_SIGNOFF.md)) | 32K, 4 slots | `us-central1-a` | 0.54722 | 2/19 | 19/19 | 35.41 | $0.02652 |

Client / engine output tokens were **299,019 / 299,019**. Client finish reasons were
length 8, stop 37, over 45 calls. All eight errors were context-window rejections
(`ContextWindowExceededError`); the scorer counts these questions as zero. The largest
observed per-call context was 44,578 tokens. vLLM recorded **3 KV preemptions**. Peak
GPU memory was 21.6 GiB. [Ledger row](LEDGER.csv#L95)

The two Test rows ran on different VMs. On `hpml-l4-zk`, the two BF16 control batches of
the frozen configuration took 38.78 and 49.42 active min on Val-13 ([FP8 ABBA](FP8_ABBA.md)).
The VM was stopped after the run, not deleted; the private run store and the
`scenarios_data` clone stay on its disk.
