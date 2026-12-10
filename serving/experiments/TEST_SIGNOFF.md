# Single-L4 Test sign-off

## Execution record

The initial 15-minute Train smoke timed out before any Test dispatch. The
replacement VM used the same two Train IDs and the approved 35-minute deadline.

The evaluation used frozen revision `40f45ad2b0224418c7844a78dda44986a727a355`.
The Train smoke finished 2/2 error-free in 11.21 active min with 12,569
output tokens on both meters. Frozen input digests matched. There were zero
preflight and transport errors.

The fresh warm Test process reported 124,121 startup KV tokens. One Test
dispatch completed with zero retries. Client and engine output counts
matched. Cleanup verified removal of the VM, boot disk and temporary NAT,
with no run snapshots remaining, at 2026-12-04 05:19:28 UTC.
[Aggregate results](../RESULTS.md#single-l4-test-sign-off)
