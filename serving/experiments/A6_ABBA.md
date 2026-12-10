# Same-VM A6 ABBA on the re-measurement machine type

## Execution record

Measured 2026-12-09 on one Standard `g2-standard-16` with one L4, `hpml-a6` in
`us-west1-a`. No `g2-standard-8` was available in any zone with a configured NAT, so
the machine type differs from the [matched re-measurement](REMEASURE.md); all four
batches of this ABBA share the VM. Runner `8ad3b21` (main with the A6 flag), scorer
`566b929`, frozen tags and examples as above. One prime after boot; every batch used a
fresh vLLM process; no batch was resumed or discarded.

| Batch | Arm | Closeness | Active min | Client output tokens | Terminal errors | Startup KV tokens |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| A1 | R0+A3+A5 | 0.55351 | 30.00 | 62,266 | 0 | 121,638 |
| B1 | R0+A3+A5+A6 | 0.47144 | 17.14 | 40,962 | 0 | 124,121 |
| B2 | R0+A3+A5+A6 | 0.59372 | 19.02 | 42,195 | 0 | 124,121 |
| A2 | R0+A3+A5 | 0.46205 | 34.94 | 78,351 | 1 aggregation | 124,121 |

| Gate | A arm (mean) | B arm (mean) | Result |
| --- | ---: | ---: | --- |
| Active time at least 20% lower | 32.47 min | 18.08 min | 44.3% lower (pairs: 42.9%, 45.5%) · passed |
| Closeness drop at most 0.02 | 0.50778 | 0.53258 | +0.02480 (pairs: −0.08207, +0.13167) · passed |
| No new terminal errors | 1 | 0 | passed |

Client output fell 40.9% (70,308 to 41,578 mean). Across the 26 paired question
differences, A6 scored higher on 10, tied on 9 and lower on 7. The two pairs moved
Closeness in opposite directions. The Wave 3 same-VM writer comparison, on a different VM
and runner, missed all three gates ([FINAL_RESULTS](../../docs/FINAL_RESULTS.md#matched-tests-of-each-output-control)).
Test was not accessed. Rows: `a6abba-*` in [LEDGER.csv](LEDGER.csv#L87-L90).
