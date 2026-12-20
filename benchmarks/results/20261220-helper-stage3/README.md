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

## 16-slot comparison

[Shared-memory control](iq5r-shm.json) on 624425f9. Keep all entrypoint
and service settings above, change only the four recorded limits
(16 sequences, 262144 context, 10 GiB KV/rank and capture sizes
4/8/16/32/48/64). Use CONTROL_CONTEXT_LEN=262144 for the candidate
smoke. Run the panel with `2 4 8 16 16`. Follow with
`python3 benchmarks/bin/run_serving_capacity.py --model qwen4-dev
--input-tokens 7680 --output-tokens 512 --concurrency 16 --salt UNIQUE
--server-metrics --output WAVE.json` and repeat with (32256,4)
and (127488,1). Choose fresh salts and compare the hashes of the token
IDs across arms. Use report.py on the guarded session directory to
retain server histograms, prompt and output identities and raw hashes
without stream chunk logs.

| Total tokens per request | Peak running | Peak waiting | Aggregate wall output TPS | Median request decode TPS | p95 TTFT s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8192 | 16 | 15 | 199.01 | 26.69 | 34.36 |
| 32768 | 4 | 3 | 50.44 | 28.55 | 33.01 |
| 128000 | 1 | 0 | 12.08 | 70.82 | 35.18 |

Peak waiting and running occur at different times. These fresh C#
declaration prompts measure full-wave time including prefill and queueing.
The two short 16-job chat waves ran at 430 and 399 TPS. This is an
initial screen. It does not establish sustainable maximum concurrency.

## Collective discriminator

At dc0055a6 run [check_tp2_collectives.py](../../bin/check_tp2_collectives.py)
in the same isolated dual-device image before loading the model.
Keep NCCL_P2P_DISABLE=1 and RADIANCE_USE_R4D_AR_QUANT=0.
[Both ranks](collectives.jsonl) use BF16 rows of width 2048, two
seeded pairs, graph replay with first/second/first inputs, and
post-loop exact checks. Measure ABBA brackets including a clone
on the in-place torch RCCL path to produce a separate output.
At four rows the rank-zero averages were 30.46 µs for clone plus
RCCL and 8.04 µs for exact R4D. At 6144 rows these were 1816 and
982 µs. The integrated PyNCCL call need not pay the same clone cost.
Use the serving comparison for deployment decisions.

[Integrated exact R4D](iq5r-ar.json) at dc0055a6 kept the control
settings and enabled RADIANCE_USE_R4D_AR=1 with compression off. Both
workers installed the custom all-reduce. RCCL remains the fallback.
This arm populated a fresh IQR_TP2_PACK_CACHE under isolated NVMe scratch.
Each packed bank was checked against its safetensors round trip. The
cache is opt-in and private. Only use with the authenticated model above.
A file stat change, packing implementation change or ABI change produces
a different identity. Corrupt receipts fail closed. Run check_pack_cache.py
in the image to test the cold/write, reuse and corrupt-receipt paths.

| Total tokens | Peak running | Wall output TPS | Median request decode TPS | p95 TTFT s |
| ---: | ---: | ---: | ---: | ---: |
| 8192 | 16 | 235.05 | 25.66 | 26.41 |
| 32768 | 4 | 55.34 | 29.85 | 29.87 |
| 128000 | 1 | 12.96 | 84.86 | 33.49 |

All 21 prompt and output ID hashes agreed with shared-memory control.
Zero preemptions. At 8K the faster aggregate wave still had a lower median
request decode rate. The solo chat reached 86.69 TPS with matching output
and the two C16 waves reached 534/517. At C16 identical greedy chat
hashes across repeats were 0/16 for shared memory and 1/16 for R4D.
Scheduling, warmup and prefix reuse were uncontrolled. Do not attribute
all short-wave differences to transport or claim universal parity. Keep
R4D for subsequent experiments. No production change.

## Matched AMD checkpoint

[MXFP4 result](mxfp4-ar.json) with the same image, 16 slots,
10 GiB KV per GPU, mode 0 full decode graphs, exact R4D and
TRITON_ATTN. Use vllm serve, the original AMD target, the recorded
BF16 draft settings and native W4A16 enabled. The log showed 40
RadianceQuarkW4A16Experts layers and 12.41 GiB per rank at load.
All prompt ID digests matched the IQ5R control. Each checkpoint
keeps its own table and execution backend. This measures the deployed
combinations, not a quantization-only effect.

| Total context | Jobs | IQ5R wall TPS | MXFP4 wall TPS | IQ5R p95 TTFT s | MXFP4 p95 TTFT s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8192 | 16 | 235.05 | 194.30 | 26.41 | 33.26 |
| 32768 | 4 | 55.34 | 54.76 | 29.87 | 31.44 |
| 128000 | 1 | 12.96 | 13.99 | 33.49 | 31.47 |

MXFP4 solo coding reached 96.48 TPS versus IQ5R 86.69. Its C16
chat waves ran at 268/309 with p95 first content of 7.92/5.79 s.
Recheck the warm path before using short-chat differences for sizing.
Keep both formats. Neither result implies an output-quality ranking.

## Expert placement

At 53b54269 use IQR_CHECK_TP=2 and IQR_MIGRATE=check on
check_tier.py with the IQ5R TP2 environment above. Both ranks use
655872 gate/up and 328192 down bytes per expert, including the
rank-local 512 bytes beyond codes. [Graph pairs](tier-check.rows)
on layer 22 cover reordered routes, protected experts, entry,
eviction and restore for M=4/32/256. All 42 observations matched
resident and each rank recorded 28 moves in 128 eligible updates.
This qualifies the isolated discriminator only. The TP1 prefetcher
remains excluded on two ranks.

## Independent context pressure

[Wide](wide.json) and [one-second resources](wide-resources.json) at
161ac5f2. Same R4D IQ5R settings except 24 slots, graph sizes also 80/96
and 11776 MiB KV on each rank. Reconstruct with the wide preset in
variants.py after stage3_config.configure. At launch the cached
packing read took about 29 seconds of total model load per rank
versus 190–191 without caching. Populating and checking it on the
first R4D run took 206–209 seconds. Startup to ready after the probe
took 103 s versus 279 s for shared memory. Different compilation cache
states, capture sizes and transport prevent attributing the full
startup difference to packing.

| Total per job | Generated | Peak active | p95 first token s | Wall output TPS | All streams open s | Peak KV |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8192 | 512 | 24 | 38.13 | 248.55 | 7.06 | 57% |
| 32768 | 512 | 16 | 121.80 | 62.44 | 3.16 | 58% |
| 65536 | 512 | 8 | 134.88 | 28.67 | 2.93 | 43% |
| 128000 | 1024 | 8 | 308.74 | 25.27 | 6.07 | 65% |

Each independent prompt had total minus generated input tokens. All
requests completed with no preemptions. Stream overlap measures first
to last output on the client, scheduler active is sampled separately.
This is a lower bound on demonstrated peak concurrency, not a sustained
capacity promise. The wide run also hit 697 and 650 wall TPS on two
24-job chat waves. During the capacity waves the two GPUs averaged
95% busy, host available RAM stayed above 47 GiB, with no observed
swap traffic. Whole-device use peaked at 31.72 GiB of 31.86 GiB
including allocator reserves. Keep more headroom for routine use.
The isolated lease completed and restored the original endpoint.

## Expert placement and HyperConnection controls

Repeat the 24-slot wave with 10 GiB KV and 2,048 cold experts
selected from the frozen [TP1 plan](../20261220-helper-stage2e/plan.json)
for a transfer screen. Both ranks preserve IDs and take disjoint slices.
The placement uses historical routing frequencies, so future tuning for
a different mix should regenerate the counts. Use variants.py at 2cca3f45
with control, ram-static, ram or hc. For hc only, run prepare_hc.py
on the merged Python tree and a fresh hc3 directory. This applies
the exact #74287 patch above the merged source with explicit bypasses
for the invariant and mixed-row guards. The log confirmed eligibility
for up to 32 rows. Fused launch counts were not profiled.

| Preset | Pinned GiB both ranks | Solo | C24 chat TPS | 24 × 8K wall TPS | p95 first token s | Peak board GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [control](control.json) | 0 | 87.36 | 658 / 698 | 249.64 | 38.18 | [29.09](control-resources.json) |
| [ram-static](ram-static.json) | 3.75 | 83.6 | 640 / 605 | 234.26 | 39.32 | [27.80](ram-static-resources.json) |
| [ram](ram.json) | 6.10 | 84.7 | 662 / 666 | 239.09 | 39.01 | [27.14](ram-resources.json) |
| [hc](hc.json) | 0 | 93.8 | 697 / 694 | 249.11 | 38.67 | [29.76](hc-resources.json) |

Pinned totals count only expert tensors. Static allocated 2015363072
bytes per rank. Migration added 32 backup slots per participating
layer and used 3274964992 bytes per rank. Both reported 11.39 GiB
model load versus 13.36 resident. Board peaks include allocator reserves.
All 24 synthetic outputs matched the control for all three variants.
Solo chat matched with either placement but differed with HC, and
concurrent chat varied across sessions. The HC trial's first C16
wave also had 4.33 s p95 to first content. No HC promotion.
Keep the resident control until a workload actually needs extra cache.

[Reinvesting memory](ram-kv.json) raised KV to 12032 MiB on each GPU
with migration. At 24 × 8K wall throughput was 241 TPS and sampled KV
fell from 66% resident to 56%. At 16 × 32K wall throughput was 61.8,
peak KV 57%, with 16 active. [Whole-device peak](ram-kv-resources.json)
over both waves was 30.02 GiB. The 24-job chat repeats were 668/678.
The extra room is measurable. A higher maximum active count with
offload has not been established by these two waves.

## Draft and GDN screen

Use the named variants at 2cca3f45. Keep 24 slots, 10 GiB KV and
6,144 prefill. Use 2112 blocks without a draft, 2304 at width seven,
2176 at width three. Adjust the GDN histogram threshold to twice the
block minus one. Each arm passed the functional and device resume
gates. Compare the same 7,680 input IDs and 512 generated per request.
Acceptance is total accepted divided by proposed on this synthetic
capacity wave. These high ratios are not estimates for agentic chat.

| Arm | Solo chat | C24 chat waves | 24 × 8K TPS | Active | KV | Accepted / proposed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Target only](no-draft.json) | 30.7 | 388 / 495 | 178.2 | 24 | 25% | — |
| [BF16 w3](control.json) | 87.4 | 658 / 698 | 249.6 | 24 | 66% | 9023 / 9807 |
| [FP8 w3](draft-fp8.json) | 93.0 | 668 / 697 | 248.4 | 24 | 66% | 8983 / 9918 |
| [BF16 w7](draft7.json) | 94.8 | 344 / 535 | 213.7 | 20 | 99% | 10319 / 14049 |
| [BF16 w3 GDN variant](gdn.json) | 88.8 | 720 / 735 | 249.2 | 24 | 67% | 9026 / 9840 |

The FP8 draft reported ROCmFP8ScaledMMLinearKernel on 31 linears
and 13.22 GiB model load per rank versus 13.36 GiB. Width seven
uses more graph rows and a different block. Queueing and new-shape
warmup contribute to lower burst rates. Keep BF16 width three as
the single experimental default. Test the GDN flags as a pair,
VLLM_GDN_DECODE_KERNEL=cuda and VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=1.
The decode symbol was not captured, and changing flags alone does not
establish dispatch or parity. The capacity result was neutral.

## Independent long prompts and shared agent history

Use the control preset with 10 GiB of FP8 KV per rank, 24 slots and
a 262,144-token cap. [Long](long.json) and [shared](shared.json) include
the commands, flags and individual token digests. Replay the independent
cases via run_serving_capacity.py with input = total minus output,
a fresh salt and --request-timeout 460. For reuse, start from a fresh
service and run python3 -B benchmarks/results/20261220-helper-stage3/branches.py
with a new output directory and a unique parent name. This primes a common
C# token sequence once per group, then sends distinct suffixes. The runner
requires the exact expected cached count on every reply. Ordinary runs
still require zero cache hits.

| Total each | Jobs active at peak | Out each | Cached each | Prime s | p95 TTFT s | Wall output TPS | With prime¹ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 262144 | 1 | 512 | 0 | – | 87.60 | 5.45 | 5.45 |
| 262144 | 4 | 1024 | 0 | – | 451.91 | 8.79 | 8.79 |
| 128000 | 16 | 1024 | 126208 | 33.57 | 4.47 | 794.45 | 302 |
| 262144 | 8 | 1024 | 258944 | 86.09 | 9.23 | 349.64 | 75 |

¹ Approximate branch output tokens divided by elapsed generation and
priming time. Excludes client fixture construction. The independent
262144 solo stream decoded at 80.03 TPS once started. All four fresh
streams overlapped for only 5.82 seconds. All shared streams overlapped
for 15.87 and 13.75 seconds respectively. No preemptions observed.
Read [long resources](long-resources.json) and [shared resources](shared-resources.json)
for the live memory and disk samples. These are single waves with forced
lengths. Sharing requires identical token history within a trusted cache
namespace. Keep unrelated tenants isolated. A shared system prompt alone
does not establish these hit rates or latency on arbitrary agent traffic.

## Two independent engines

[Pair](pair.json) uses pair_launch.py and paired.py in the same four-core
allocation. One process per visible card, 3 GiB KV each, 131072 context,
4608 prefill and eight slots each. Both engines passed service smoke and
GDN resume separately. Cold parallel packing took about 452 seconds.
Model load was 24.27 GiB each and board peak reached 30.61 GiB. See
[smoke_and_chat](pair-resources.json) for concurrent resource samples.
The capacity phase in this receipt is just teardown.

| Submitted short chats | One engine with other idle | Static striped pair |
| ---: | ---: | ---: |
| 8 | 156 | 346 / 381 |
| 16 | 254 | 334 / 422 |
| 24 | 261 | 507 / 522 |

Solo rates were 89.8 and 89.5 TPS separately. At 24 submitted, striped
p95 first token was 6.73 / 6.36 s versus 0.51 / 0.49 s on the TP2 control
at 658 / 698 aggregate TPS. The pair queues above 16 slots. This compares
operating options with different budgets and batching, so cannot isolate
the cost of communication alone. Prefer TP2 for this host. Keep TP1 for
workload isolation when a card is unavailable.

## Operating decision

Use the control preset for follow-up, with BF16 width three, exact R4D,
resident experts and direct disk lookup. Budget admission by fresh
tokens and measured reuse. Favor 128000 as the normal ceiling per request
and reserve fresh 262144 for latency-tolerant work. Avoid deploying
the high-water KV experiment as a default. Neither sampled active counts
nor these screening rates certify sustained capacity or release parity.

## Quark expert-only parameter offload

The [resident MXFP4 control](mxfp4-ar.json) and both experiments use
the same 16-slot TP2 setup with native AITER_TRITON_MXFP4_BF16, BF16
DFlash2 width three and disk BF16 Engram. Replace --cpu-offload-gb=0
with the arguments in the referenced JSON. Parameter matching targets
experts. It does not select experts from live routing heat.

* [UVA](mx-uva.json), rh3-cISWqjmL. With --cpu-offload-gb=1
  --cpu-offload-params experts both ranks logged 1.12 GiB at selection
  and model load fell from 12.41 to 11.30 GiB. The limit is checked
  before the next tensor. No split inside a parameter. Solo fell from
  96.48 to 78.9 TPS. C16 chat reached 295/352. At 16 × 8192, 512 out,
  all 16 prompt and output digests matched resident. Wall TPS was
  221.56 vs 194.30, p95 TTFT 25.19 vs 33.26 s and median decode
  22.62 vs 23.18 TPS. One wave, with concurrent CPU compilation and
  checkpoint download during the offload trial. No speed recommendation.
  The UVA and resident sessions did not collect hardware traffic samples.
* **Rejected** [grouped prefetch](mx-prefetch.json), rh3-HpO6gzsK.
  Group eight, one layer per group, one step ahead, experts only.
  Rank zero logged five modules and 1.0695 decimal GB offloaded with
  0.2139 GB static pool. The model-load log still read 12.41 GiB.
  Smoke and prefix resume passed. Solo was 55.5 TPS. During the first
  eight-chat wave the engine reported GPU Hang and the stream had no
  choices. At 19:42:52 UTC on December 20 the kernel logged MES queue
  removal failure on 0000:06:00.0 and a reset. The reset succeeded
  at 19:42:54 with loss of device memory. No cause attributed. No retry.
  The failed trial has status 1. The prior experimental endpoint was
  restored and passed health, chat, reasoning, tool and stream checks.
  Keep this combination excluded. Do not infer a pass from partial rows.

No general CPU weight offload is recommended in the resident profile.

## 10 GiB resident profile follow-up

[Envelope](envelope.json) and [resource counters](envelope-resources.json)
used the control preset. Run stage3_panel.py with 2 4 8 16 16 followed
by eight counts of 24. Reuse the independent capacity commands above
with a distinct salt per wave. All 192 chats across the eight C24 waves
returned content and a finish event. Summed output divided by summed
wave wall time was 602.69 TPS over 81.55 seconds, range 468–674 TPS.
The separate CPU reference build and staging overlapped early parts
of this session. No throughput attribution to unrelated host activity.

| Each | Generated | Active peak | Wall TPS | p95 TTFT s | All streams open s | Peak KV |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32768 | 512 | 16 | 61.27 | 124.26 | 3.07 | 66% |
| 65536 | 512 | 8 | 28.74 | 134.30 | 2.63 | 49% |
| 128000 | 1024 | 8 | 25.28 | 308.26 | 6.41 | 75% |

No preemptions recorded. Board peak 28.50 GiB. Both GPUs averaged 95%
busy over the three capacity waves. Whole-host swap recorded 104 pages
in and zero out. The 10 GiB preset covers these cases with more margin
than wide. The long prefill delay is material. Apply the latency budget
before allowing that many fresh prompts to start at once.

## Flash-Next standalone reference

This comparison uses a separate model, engine, KV format, MTP and **lossy**
WHT6 TP transport above the engine threshold of 128 KiB. Never compare
these TPS directly against Qwen4 as a kernel or quantization speedup.
The vLLM defaults were untouched. Both devices are R9700s. The observed
power caps were 210 W (03:00.0) and 300 W (06:00.0), left unchanged.

* Build [StillDeadcode 2.11.0](https://codeberg.org/StillDeadcode/radiance/src/commit/127f164786e107d2c93c7021d9711db1c06a4a43)
  using upstream/iqr-preview/build-reference.sh with BASE_IMAGE set to
  the image in flash.json. Limit the build to three CPUs, -j 3, 9 GiB.
  The server-side build used CMake 3.31.6 and gfx1201. Engine SHA256
  1d26f0772df4abb18dc310fb185db8e5f75b6f9f1ee6b5015e764220879e31aa,
  libr4d.so 5c14e0881b64d4f09ae2b94b0814b9a8a612270fcc9a284d4e7d223833645c7d.
* [IQR-V4 model](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4/tree/679c943216e5a33da5f458b5da378586219e874b)
  qwen3.8-next-flash-iqr-v4.rad, 121678372864 bytes, verified SHA256
  25aff8c950f4b823bc8b77c8184ed48827cb47058ffce08ae2c83b12e021fea0.
* [Reference configuration](flash.yaml) follows the card with 768 MiB
  headroom instead of 96, explicit disk n-grams and routing statistics.
  Use a fresh authorized experimental lease and isolated container for
  each run. Preserve the two render nodes, four CPUs and 36 GiB cgroup
  cap with no swap. Read-only mounts for /build, /models and receipt
  config at /settings/config.yaml. Write statistics to isolated /stats.
  Set RADIANCE_HOME=/build/radiance_home and ROCR_VISIBLE_DEVICES=0,1
  after verifying PCI identity. Run /build/bin/radiance --config
  /settings/config.yaml --check without devices first. Then serve without
  --check, container 8000 bound only to 127.0.0.1:18746 on the host.
  From repository root run python3 -B benchmarks/results/20261220-helper-stage3/flash_panel.py
  with httpx. Save stdout as short.rows. Shut down gracefully to collect
  final mover counters. flash_receipt.py reduces the guarded session.
  Use smoke_and_chat in each resources file. Capacity covers teardown.
* C1 solo requests 512 output tokens, C4/8 short up to 192, long
  roughly 8800 input and 128 generated. TPS includes prefill. Sampling
  every 400 ms saw up to eight active on short C8, only five in the
  first long C8 run. Peaks can miss short jobs.

| Trial | Solo | Short C4 | Short C8 twice | Long C1 / C4 / C8 | H2D GiB | D2H GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Dynamic](flash.json) | 244 | 440 | 604 / 589 | 60 / 70 / 69 | 401.10 | 11.32 |
| [Hot quarter](flash-pin.json) | 253 | 459 | 602 / 611 | 61 / 73 / 69 | 409.85 | 1.98 |
| [4096 budget](flash-batch.json) | 244 | 438 | 592 / 601 | 59 / 66 / 67 | 287.23 | 12.28 |
| [4096 budget and checkpoint interval](flash-4096.json) | 244 | 438 | 598 / 608 | 60 / 63 / 66 | 256.62 | 12.48 |

Movement sums both engine movers over the whole panel. It excludes
other PCIe traffic. All four used host-pool-mib 12288, i8 KV, 8 slots,
200000 configured maximum, MTP3 and a 4096 MiB prefix pool. The baseline
reported 5.98 GiB of experts in RAM per rank, 8591/8560 promotions,
6373/6360 demotions and 376 accepted of 414 drafted on solo. Hot quarter
uses [the same workload's decode profile](flash-profile.json) mounted at
/settings/profile.json, pinning 6247 units per rank. This favors the
pinning trial. Keep dynamic until a distinct workload supports a change.
At 4096 budget alone the checkpoint interval limited chunks to 2048.
Raising both cut H2D by 36% but did not improve wall throughput.
Retain 2048. VRAM reached about 31 GiB per GPU. No maximum-context,
quality, sustained reliability or production claim.

[Disk overflow](flash-ssd.json) at 7168 MiB host pool failed placement
before serving. Rank zero needed 1287 more units, 1.49 GiB, whose stored
form could not supply the runtime layout by file read. This is not a
measured SSD throughput result. No disk expert promotion. N-gram disk
reads worked independently. No duplicate checkpoint or repacking.
