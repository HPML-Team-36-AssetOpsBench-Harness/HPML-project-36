# Wave 3D · A6 at C4/S4 and C6/S6

Wave 3C found a large reduction in writer output on Train-32. On Val-13,
one C6/S6+A6 repeat had two connection errors and the other completed
13/13 with 0.58351 Closeness in 11.47 minutes. The earlier batch's exact
output-token parity does not establish when each connection failed.

Wave 3D runs D1 → C1 → C2 → D2 on one L4. Both arms use R0+A3+A5+A6.
D uses C4/S4 and C uses C6/S6. Use BF16, 32,768 context, 0.965 utilization,
MTP off, prefix off, and the frozen Val-13 inputs. Each batch starts a
fresh IAP tunnel and vLLM process, checks the warm cache and startup KV
of at least 115,000 tokens, and queries `/v1/models` before dispatch.

The single-attempt completion transport allows three retries after
HTTPX `ConnectError`, with 0.5, 1, and 2 seconds of backoff. The HTTP and
SDK layers do not retry status errors, read or write failures, post-connect
disconnects, or incomplete responses. Compare client and engine output
tokens exactly after each batch. Require 13 scored evaluations and zero
transport, context, or preflight budget errors. Generated-code aggregation
errors remain in the task scores as zeros. Bank every batch locally and
verify cloud cleanup at exit.

## Wave 3D batches

All four batches ran on one Standard `g2-standard-8` in `us-central1-a`,
allocated on placement 5. The package set matched Wave 3C and the harness
revision was `a307535`. The initial cold process exposed 71,990 KV tokens
and received no benchmark traffic. Active time across all batches was
63.11 minutes, excluding startup and shutdown.

| Batch | Startup KV | Client = engine output tokens | Active min | Output tok/s | Closeness | Scored | Exact | Aggregation errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D1 · C4/S4 | 121,638 | 37,239 | 15.98 | 38.83 | 0.55475 | 13/13 | 1/13 | 0 |
| C1 · C6/S6 | 124,121 | 35,920 | 13.13 | 45.60 | 0.48602 | 13/13 | 1/13 | 1 |
| C2 · C6/S6 | 124,121 | 41,923 | 14.62 | 47.80 | 0.52653 | 13/13 | 0/13 | 0 |
| D2 · C4/S4 | 124,121 | 41,570 | 19.38 | 35.74 | 0.55123 | 13/13 | 1/13 | 1 |

All batches passed the calibrated gate, with exact output-token parity,
zero transport, context, or preflight budget failures, and zero KV
preemptions. The C1 and D2 aggregation errors each contributed a zero task
score. Independent GCP inventory queries confirmed the absence of Wave 3D
VMs, disks, snapshots, routers, and NATs after cleanup.

## Val-13 2 × 2 matrix

Each row is the mean of two batch repeats on identical frozen questions.
Use the published Wave 3C A1/A2 and B1/B2 as historical A5 controls. B1's
aggregation error remains in the historical score under the Wave 3D rule.

| Concurrency | Writer | Wave and repeats | Mean output tokens | Mean active min | Mean output tok/s | Mean Closeness |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| C4/S4 | A5 | 3C A1/A2 | 62,338.0 | 26.74 | 39.52 | 0.57703 |
| C4/S4 | A5+A6 | 3D D1/D2 | 39,404.5 | 17.68 | 37.29 | 0.55299 |
| C6/S6 | A5 | 3C B1/B2 | 59,391.5 | 21.30 | 46.64 | 0.51045 |
| C6/S6 | A5+A6 | 3D C1/C2 | 38,921.5 | 13.87 | 46.70 | 0.50627 |

| Contrast | Output tokens | Active time | Paired Closeness Δ | Wins / ties / losses |
| --- | ---: | ---: | ---: | ---: |
| A6 at C4/S4 · D−A | −36.79% | −33.86% | −0.02405 | 8 / 9 / 9 |
| A6 at C6/S6 · C−B | −34.47% | −34.87% | −0.00417 | 11 / 5 / 10 |
| C6/S6 vs C4/S4 with A6 · C−D | −1.23% | −21.54% | −0.04672 | 7 / 10 / 9 |

The D−A and C−B contrasts span different VMs and transport revisions.
They describe the observed changes across waves. The C−D contrast was
measured in the same-VM ABBA and shows a 3.81-minute speedup with a lower
mean Closeness at C6/S6. D repeated at 0.55475 and 0.55123, close to each
other and below the historical C4/S4 control mean.
