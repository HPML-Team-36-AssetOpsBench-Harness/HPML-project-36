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
