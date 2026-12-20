# Stage 3 · ai-deploy dual R9700 performance campaign

Scope is draft !113. Main 3187578c and helper ac6d9489 were merged
without rebasing either parent in 3386252f. All 48 automatic PR tasks
and both release packaging tests passed. Check
[the frozen RC1 scope](../../../docs/numerical-assurance/IE027_RC1.md)
before comparing. It does not cover the new image, IQ5R or extra slots.

## Correctness integration before tuning

[0.35 build](../../../upstream/vllm-qwen4-engram/v035/README.md) at 2c75d177.
The first attempt with 4d2b41d0df30 failed during Dynamo compilation
in an inactive certified-prefill probe. The previous endpoint passed
its restoration checks. The conditional registration fix produced
22e85a20864a. Run the rendered RC1 service in a separate project with
this image, vllm serve entrypoint and RADIANCE_USE_R4D_AR_QUANT,
RADIANCE_USE_R4D_AR, RADIANCE_DYNAMIC_WIDTH, RADIANCE_DRAFT_RERANK
and RADIANCE_VERIFY_HEAD set to zero. Keep environment, guard and
cache isolated. Use the existing 1,500-second supervised lease and
restore the original d08e2271326f endpoint with the original smoke
and stream checks on every exit. Only map renders 128 and 129
(03:00.0 and 06:00.0), never the integrated device.

Run rh3-pR4YYiXy observed 40 RadianceQuarkW4A16Experts, direct
io_uring Engram with 16 workers, a 2,176-token block, GDN norm4
and the helper R4D prefill path. [Loopback smoke](mx-control.json)
passed models, chat, reasoning, tool and stream checks. All three
[device resume cases](mx-gdn.json) passed at a 6,144-token prefill
budget. Use benchmarks/results/20261218-ie027/draw/gate/smoke.py
with CONTROL_CONTEXT_LEN=131072 and benchmarks/bin/check_gdn_prefix_resume_live.py
with --cache-block-tokens 2176 --prefill-budget 6144. The 64-token
smoke was during startup. Exclude it from throughput comparisons.
The full RC1 parity suite has not been repeated on this image.

## IQ5R sharding and isolated replay

Stage the same 47,526,395,904-byte RAD file as Stage 2E on the
model mount. Verified full SHA-256 d48a182a1ac7d37fa9f31e5588839794c742d21daead681effb4d3267cc5e094.
Use StillDeadcode ABI 127f164786e107d2c93c7021d9711db1c06a4a43.
Build the rank-aware adapter with `c++ -std=c++20 -O2 -fPIC -shared
-I"$w/abi" routed.cpp dense.cpp -o "$w/routed3.so"` from
upstream/iqr-preview. Keep the original TP1 adapter for rollback.

At 792dc56c split Q, K, V and Z independently for flat GDN and
gated Q, K, V independently for QSA. Preserve 128-column group
boundaries in both dense planes. Partition the vocabulary and both
routed matrices, reduce the routed partials before adding the
replicated shared expert once. Keep expert placement resident.

The initial single-process test rh3-ggxbMjWG stopped at a device
guard after a graph capture. No model launch. At c0c9b4d1 run
[check_tp2.py](../../../upstream/iqr-preview/check_tp2.py)
in separate rank processes inside the candidate container with
the same mounts as [stage3_config.py](../../../upstream/iqr-preview/stage3_config.py).
[Layer 22 results](iq5r-shards.jsonl) at M=1/8/128 matched the
independent unpacked CPU reference within the existing 3% relative
L2 screen on each rank and the host sum (worst 1.14%). All 12
replays matched eager exactly across reordered and restored routes.
The host sum does not exercise RCCL or qualify full-model parity.

## First live TP2 IQ5R

Run rh3-I0Vp2Qee passed the rank probe and failed offline server
startup. The Python launcher ignored the positional model path and
tried the CLI default. Commit 624425f9 passes the local path explicitly.
Keep offline mode. Run rh3-toUW7g6g then passed [smoke](iq5r-control.json)
and [all three GDN resume checks](iq5r-gdn.json). The logs reported
13.36 GiB per rank at load, 0.34 GiB for graph capture, and 304,884
planner tokens with 2.5 GiB FP8 KV per rank. Actual startup to ready
was 357 seconds after the isolated probe. The prior experimental
service passed restoration in 74 seconds. The production service
stayed stopped.

Use the configuration adapter above at 624425f9. Rerun
`python upstream/iqr-preview/stage3_panel.py 2 8 16` on the loopback
server after the functional checks. [Stream receipts](iq5r-two.jsonl)
include output counts, finish, hashes and first-content latency.
DFlash2 BF16 width 3, direct io_uring, shared-memory RCCL, two
scheduler slots and 131072 context. The 768-token solo code request
ran at 73.25 output tokens/s wall. Sixteen submitted jobs yielded
162.58 aggregate with 21.55 s p95 to first content. At most two ran
at once. First C2 included a 6.26 s first-content outlier. Keep cold
and repeat measurements separate. This establishes a baseline for
sizing and transport experiments only.
