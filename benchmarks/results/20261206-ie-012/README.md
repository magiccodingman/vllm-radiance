# IE-012 target execution contract

This draft stacks on IE-011 [!73](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/merge_requests/73)
at `76a8ad7631a514c9a35131215c8324fbdc940ff1`. The qualified service
container and the QKV-only verifier are separate from these two
disposable target workers. Both workers used the pinned AMD TP2 image,
loopback-only serving, separate process/device cache arenas, and sealed
original prompt IDs. Within each worker the request pair ran with fresh
salts and explicit prefix resets. The workers used the same prompt
priming procedure and independently recreated the target's cache state.

The selected position was 12298. Original target telemetry and both
live executions agree on the accepted input and full native schedule:
one owner decode row followed by the peer's 1,417-row prefill, M1418.
Both peers preserved exact wires. Token 13 and the original 0.75 margin
reproduced. Full 248,320-entry BF16 logits matched across independent
workers and across probe-off/on. The archived QKV-only verifier consumed
the same owner input at that position, picked 198 and had a zero margin.
The archival target had top-five telemetry. Full-logit equality is
between the freshly recorded faithful target reference and recomputation.

Per rank, layer-0 convolution and recurrence for both logical owners
matched before and after the selected forward, with distinct bound slots
and the exact target row spans. Layer-3 owner's previous FP8 KV row
stayed unchanged and the written current row matched across workers.
These are sampled native state checks. The transaction boundary is
discarding the disposable GPU workers' process state. No scratch state
was copied into the control or a verifier. Full-cache or scheduler-state
grafting was outside this result.

With both peer-prefix salts primed and the peer omitted from scheduling,
the selected step dropped to M1. The owner's wire still matched and its
full logits differed. This negative control excludes downgrading the
contract to token agreement or treating owner-only replay as an exact
substitute for mixed target geometry.

## Counterfactual guard and cost

The follow-up preserved the two prompts, cache priming and accepted
owner input. With normal scheduling, the first and last controls each
reached the original M1418 profile and recovered the same full logits.
Delaying the peer by 650 ms put the selected owner at M1. Reversing
arrival order at the original 2 ms gap put it at M2. Both negative
controls retained 10,880 cached tokens for each peer and both original
request wires, including token 13, but neither preserved full logits.
These controls vary peer timing/ordering, with the measured schedule as
the discriminator. They do not claim to exhaust all equivalent geometries.

The QKV-only verifier committed 68 of 138 observed draft proposals on
the archival four-wave trace. One of eight archival outputs missed strict
parity. These are witness counts, not an operational fallback-frequency
estimate. Neither a prompt predicate nor a score margin establishes an
exact replay capability. A general candidate would need an admitted
schedule with the original peer prefill geometry, identically committed
history, trustworthy current state and an isolated commit/rollback
boundary. This evidence supplies no general mechanism to obtain that
geometry on demand after both verifier peers have already prefetched.

Matched whole replay with the loaded target took about 8.15–8.31 seconds
per pair including cache reset and both primers. At 24 paired output
tokens this is about 2.9 output tokens/s for the whole reconstruction
workflow. It is not production throughput or incremental verification
latency. A ready-worker point sample reported 16,547 MB VRAM per GPU.
Host minimum MemAvailable and pressure are recorded separately in
`resources.json`. The individual diagnostic scratch arenas remained
bounded at 2 MiB each.

No general live fallback was admitted. A dedicated reference route that
owns its scheduling and cache from the start is the next architecture to
evaluate if the existing target contract must remain exact. Preserving
this result as an offline oracle leaves a separate review decision about
any new deterministic reference. The conditional expanded serving gate
was not entered.
