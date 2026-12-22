# Qwen4 FP8 qualification

This campaign targets two Radeon AI PRO R9700 cards (gfx1201) on ai-deploy.
The v0.34 production configuration was the original comparison and rollback
reference. Check [RC1 evidence](../numerical-assurance/IE027_RC1.md) and the live deployment before selecting a rollback image. Use the qualification gates in TESTING_POLICY.md and RELEASE_POLICY.md.

## Candidate review

The staged candidate is image
`sha256:dfeb412d023a1e25bdc2114464f33ac835baf30545b7bbd05c3d70907483c10c`.
It passed the unchanged 326-case LFM3 gate, TP2 cold start, three exact
GDN prefix-resume cases, and structured retrieval with an 8,192-token
prompt. The rendered Qwen4 service differs only in image identity from
the broader tested profile. The only inspected Python or JSON source
change is the width-7 convolution correction. The
[exact-image live gate receipt](../../benchmarks/results/20261204-qwen4-candidate/final-image-live-gates.json)
records streaming and non-streaming retrieval through 130,048 tokens,
12 native long-context tool cases, 30 sampled tool requests, both
40-request wire gates, and four XGrammar isolation cases. The matched BetterBench
evidence below applies to the earlier image
`sha256:41a08452c3fea94ac2b633edea69d59f808810f1bae099d8702666ddcf1bd0ba`.
See the [rebuild and live recheck](../../benchmarks/results/20261204-qwen4-candidate/lfm3-native-precision-image.json).
Use the [build and model manifest](../../benchmarks/results/20261204-qwen4-candidate/manifest.json)
and [runtime recipe comparison](../../benchmarks/results/20261204-qwen4-candidate/quark-runtime-recipe-rebuild.json)
to trace its inputs and the distinct rebuild identity.

| Review area | Evidence |
| --- | --- |
| Installed release and Qwen4 checks | [Final image CPU plans](../../benchmarks/results/20261204-qwen4-candidate/final-image-release-cpu.json), [installed contracts](../../benchmarks/results/20261204-qwen4-candidate/final-image-contracts.json) |
| Engram | [Final image worker io_uring and direct I/O evidence](../../benchmarks/results/20261204-qwen4-candidate/final-image-engram-activity.json), [final image reader and KV gates](../../benchmarks/results/20261204-qwen4-candidate/final-image-contracts.json) |
| Native serving | [Shared-memory restart, GDN, JSON and tool gates](../../benchmarks/results/20261204-qwen4-candidate/integrated-shm-functional-gates.json), [XGrammar isolation and open-object wire](../../benchmarks/results/20261204-qwen4-candidate/integrated-shm-release-gpu.json) |
| Sustained load | [Shared-memory soak and transport comparison](../../benchmarks/results/20261204-qwen4-candidate/integrated-shm-mixed-soak.json), [peer IPC soak](../../benchmarks/results/20261204-qwen4-candidate/quark-integrated-mixed-soak.json) |
| Final image serving | [Exact-image cold start, restart, 128K retrieval, GDN, XGrammar and tool wire gates](../../benchmarks/results/20261204-qwen4-candidate/final-image-live-gates.json) |
| Final image capacity | [216-request sustained-load run](../../benchmarks/results/20261204-qwen4-candidate/final-image-mixed-soak.json) |
| Final image numerical and graph checks | [FP8 QSA, GDN and all four Engram modes](../../benchmarks/results/20261204-qwen4-candidate/final-image-native-oracles.json) |
| Unpacked Triton GDN candidate | [Matched MTP probes and throughput](../../benchmarks/results/20261204-qwen4-candidate/graph-triton-unpacked-gdn-mtp.json), [restart and live correctness](../../benchmarks/results/20261204-qwen4-candidate/graph-triton-unpacked-live-gates.json), [216-request soak](../../benchmarks/results/20261204-qwen4-candidate/graph-triton-unpacked-mixed-soak.json) |
| Existing Quark support | [Installed numerical oracle](../../benchmarks/results/20261204-qwen4-candidate/quark-integrated-gpu-oracle.json), [TP2 serving](../../benchmarks/results/20261204-qwen4-candidate/quark-integrated-tp2-serving.json) |
| Deployment | [Final image Compose render and rollback identity](../../benchmarks/results/20261204-qwen4-candidate/final-image-deployment-render.json), [operating envelope](#shared-memory-operating-envelope) |

Keep the concurrency limits and Engram placement specific to the
tested profile. Concurrent host KV restore remains outside it. Four matched
TP2 C2 waves on the unpacked Triton GDN profile verified both host transfers
per wave and 10,880 cached tokens per request, with one of eight output
pairs exact. Both arms varied across repetitions, including device-warm
requests with zero external loads. The comparison does not isolate an
offload-copy defect. See the [host KV replay receipt](../../benchmarks/results/20261204-qwen4-candidate/graph-triton-unpacked-hostkv-resume.json).
The original production deployment and rollback materials remain the
rollback reference.

## Revisions

| Input | Initial identity |
| --- | --- |
| Radiance base | `6bc98ed78541db19d394fe9cd73fd4d910c1a7a3` |
| Native vLLM control | `937ab3837e9b19af5e79681c800e3c2edd3920e5` ([Qwen4 MoE PR](https://github.com/vllm-project/vllm/pull/71659)) |
| Engram disk candidate | `7bbf3d4b5aee9e80137d476d15889114828e7420` ([ROCm disk PR](https://github.com/vllm-project/vllm/pull/69479)) |
| Official Qwen FP8 checkpoint | `Qwen/Qwen4-35B-A3B-FP8` at `4d35041fcd017a5608bd83bb65388757919d029c` |

The control builds public vLLM from its pinned ROCm recipe, with vLLM, AITER
and FlashAttention targeting gfx1201. The upstream recipe declares ROCm 10.1,
PyTorch 2.14.0, Triton 3.8 from `669b31ac`, and AITER v0.1.29.post1. Record
actual installed versions and build inputs before relying on the image.
The Qwen4 launch image published for MI355X uses a separate runtime fork and
gfx950 kernel payload. It is a reference only.

The merged vLLM source declares XGrammar 0.2.9 and retains its
Qwen4Exp config adapter. The ROCm test requirements pin Transformers 5.25.1.
The released model's native encoder and its chat and parser interfaces are
part of the smoke tests.

## Qualification order

Print the pinned candidate's registered gates with
`python tools/radiance.py qualify qwen4`. Use the candidate endpoint
for shared serving gates by setting `BASE_URL` to its loopback
`/v1` URL and `QWEN4_TEST_PORT` to its port for the native gates.
The operating-envelope and sustained-load runs described below add
capacity and performance evidence. The unified stack upgrade also
requires the existing upgrade and release plans.

1. Verify all weights and checkpoint code by published hashes. Boot the
   isolated upstream control with FP8 KV, TP2, no general weight offload,
   and RAM Engram. Verify native chat, tools and reasoning plus basic QSA and
   GDN execution and collect a short decode sample.
2. Build the Radiance candidate while retaining applicable shared regressions.
   Compare dispatch, graph and collective modes, and native MTP in small
   matched trials before integrated qualification. Record rejected variants.
3. Test disk Engram separately against the RAM reference and compare exact
   lookup rows, output, memory use, IO, startup and long/concurrent behavior.
4. Run applicable release gates and establish the supported context and
   concurrency envelope with actual workloads before requesting promotion.

The per-request XGrammar overlay remains necessary on the control source.
The manager now passes the request-selected backend into a static compiler.
Keep both source layouts covered by the installed-image request-isolation
and live KORMo regressions while migrating.

## Priority 1 disk Engram amendment

The goal is to reclaim the roughly 19 GiB of pinned FP8 table memory for
useful inference capacity on ai-deploy's 64 GB system. Keep RAM as the
correctness reference. After the RAM smoke, qualify buffered ROCm disk access,
then compare direct pread and direct batched io_uring. Investigate prefill
overlap as a separate change and qualify it only if evidence supports it.

- [RFC 66467](https://github.com/vllm-project/vllm/issues/66467) reports
  1,116 / 616 / 806 / 950 output tok/s at 32K and concurrency 16 for pinned,
  buffered, optimized reader, and the full multi-change prototype. It used
  a single GB300, a Qwen3.8 Flash Next NVFP4 checkpoint with FP8 PLE, 64 KiB
  OS pages and two Gen5 SSDs in RAID0. Those results do not predict TP2 gfx1201.
- [Reader PR 66464](https://github.com/vllm-project/vllm/pull/66464), open at
  `4b93f3bd425e6e021250644e66deeaca50709812`, adds aligned batched span reads
  in the existing fs_io extension. It coalesces and deduplicates reads and
  exposes explicit buffered, pread and io_uring reader modes. Verify exact
  rows, short and bad reads, block boundaries and fallback instrumentation.
- [Overlap PR 66941](https://github.com/vllm-project/vllm/pull/66941), draft at
  `781b1a7880c5ff62db0ff0cc49a4b27a161acb55`, builds on #66464. Its next-chunk
  prediction overlaps only chunked prefill. Test correct, partial and wrong
  predictions, asynchronous failure, staging lifetime, and request isolation.
- The host kernel allows io_uring_setup. A disposable container with Docker's
  built-in seccomp profile returned EPERM. Retain direct pread as the control
  and fallback. Test any narrowly scoped profile in an isolated container
  and require actual reader backend reporting. The production security profile
  needs a separate review before changing it.

Measure both matched workloads and the independent capacity ceiling of each
mode. Capture physical and pinned RAM, reclaimable cache, NVMe IO and latency,
queue depth, CPU/GPU overlap, TTFT, TPS, ITL, errors and preemptions. Measure
cold and warm cache behavior without dropping the shared host page cache.
Before allocating recovered RAM to host KV, verify actual QSA and recurrent
GDN state restore with FP8 KV and native MTP through the existing cache
infrastructure. Include restart, graph replay and sustained-load evidence.

RDNA4 !56 was merged to main at `6c8a03b30ed62dac3b6d98238198954a4c90ed72`.
Keep its remaining installed-image and TP2 Quark/GDN gates on a separate
test slot. Report regressions to AI Experimentation Local and integrate
approved corrections through main.

### Initial ai-deploy reader evidence

The #69479 diff applies to the exact baseline. Stacking #66464 leaves
documentation and test conflicts which need reconciliation. Its runtime
diff applies after #69479. The reader PR received an approval on its audited
head after earlier requested changes. #66941 remains draft with no submitted
reviews at the audit. Its stacked test conflicts also remain open locally.

Compiled the upstream fs_io span reader from #66464 as an isolated CPU
extension. All 24 upstream byte-level tests passed with host io_uring and
with Docker's default direct pread fallback. All 24 also passed with active
io_uring in a disposable non-root container with all Linux capabilities
dropped. That test derived its seccomp profile from Docker 29.7.2's pinned
moby/profiles/seccomp v0.2.3 default and added only the three io_uring syscall
rules. No production policy was changed. The reader tests cover file bytes,
duplicates, alignment and short or invalid reads. They do not qualify
model-level TP2, staging overlap, or host KV restore.

A CPU feasibility probe sampled real 128-byte E4M3 spans across the pinned
Qwen4 checkpoint revision. All reads matched the buffered reference byte for
byte. Over five independent seeded batches at each size, median milliseconds
for direct pread versus direct io_uring were 0.52 versus 0.13 (16 rows),
14.98 versus 2.31 (512), and 236.64 versus 33.87 (8,192). Both direct modes
used two workers and queue depth eight. This is a preliminary same-span
comparison under background build load. The run did not reset file cache,
control job ordering effects, or measure model latency. Use the receipts
in the ai-deploy campaign scratch directory as feasibility evidence.

The combined ROCm and reader source now passes a clean application check
against the pinned control. The staged test reconciliation keeps ROCm
enabled for shared graph replay and exercises AMD embedding equivalence
in buffered and explicit direct pread modes. Full candidate patch SHA-256
`a33bda8e3b03d8ebbfb9a473028db17a10697cdaf4206805e8016dfc489c8660`.
These are source checks. Wait for the RAM control before model-level testing.

The overlap-only comparison from #66464 head to #66941 head touches the
NVIDIA model state, the shared disk embedding code, config and tests. AMD's
model state needs its own call into that shared staging seam. An unchanged
import would leave AMD retrieval synchronous. Verify that prediction uses
eligible prefill requests and that the next step validates row IDs before reuse.

Native KV offload is wired through OffloadingConnector in the baseline unless
the simple connector is explicitly enabled. Its size setting is total across
TP ranks. The inspected scheduler exposes reusable-prefix lookup and restore,
so additional host bytes cannot be counted as an equal increase in active
GPU KV. Measure restored groups and work avoided separately from peak active
context and concurrency, with controls for QSA, GDN resume and MTP.

### Control build iteration

The all-source control reached a 1,837-object FlashAttention rebuild while
the host was still serving Qwen3.8. For the control, reuse the upstream
ROCm 10.1 base image
`vllm/vllm-openai-rocm@sha256:e5babe13cc8ac4e094e86137090864bef6a7f6d32330d54e7d82a8011dde8654`
as both stack and runtime. Compile public vLLM `937ab3837` for gfx1201 from
an archive of the pinned source. Build-only changes bound CMake work to two
jobs and stamp an explicit local version tied to that source SHA.

The base reports PyTorch 2.14.0+rocm10.1.0 with gfx1201 objects, Triton
3.8.0+git669b31ac.rocm10.1.0, AITER 0.1.29.post1, XGrammar 0.2.9 and
Transformers 5.25.1. The baked AITER arch label covers gfx942/gfx950, so
verify the actual gfx1201 dispatch on hardware before relying on an AITER
path. Use the control to compare native behavior and measure dispatch.
The verified checkpoint's Qwen4Tokenizer generated 30 identical native
chat tokens on two invocations with Transformers 5.25.1 in a non-root
CPU-only container with no network access.

### Dual R9700 smoke and matched short decode

The pinned control image is
`sha256:a39ebc542dfd39f2ec84c0e198b262a32b4b12546c07c3e459be1fb509fe82dc`.
Native Qwen4 started at TP2 with 8,192 context, concurrency one, FP8 KV,
zero general CPU weight offload, and 18.3 GiB of model weights per GPU.
The first run failed in RCCL communicator initialization at
`hipIpcGetMemHandle`. Explicit `NCCL_P2P_DISABLE=1` selected shared-memory
transport and passed. Preserve the failed run for collective investigations.

The runtime reported QSA Triton with FP8 KV, Triton/FLA GDN prefill and
FP8 Triton experts. Chat, reasoning-field parsing and native tool calling
passed. Both ranks captured graphs. In three warm 64-token C# repetitions,
median single-stream output TPS was 23.5 eager, 52.6 graph, and 63.9 graph
with one native MTP draft token. MTP accepted 166 of 213 measured drafts.
Natural-stop outputs matched token-for-token through EOS at token 60. A
forced 64-token minimum suppressed that EOS and exposed different eager
and graph continuations. These measurements are smoke evidence only.

The disk reader experimental layer is
`sha256:6107c51c212684c124ad76997157da8e53fcea096a78b3f22647af2c46b5c28d`.
It adds the reconciled reader patch and recompiles only the pure C++
filesystem extension. The installed reader passed 24 byte-level tests
under each Docker profile, with explicit runtime backend validation.
With FP8 KV, graphs and one MTP token, buffered Engram measured 63.5 TPS
and direct io_uring measured 62.8 TPS. Both matched RAM output through
natural EOS. The direct worker log confirmed O_DIRECT with io_uring.
Container memory at the smoke checkpoint was 44.0 GiB RAM-backed, 28.3 GiB
buffered and 9.3 GiB direct. Shared memory fell approximately 19.1 GiB
in both disk modes. All three reported zero container swap. These are
cgroup measurements at a matched smoke checkpoint, not usable KV capacity.

Two 4,095-token C# io_uring probes read about 58 MiB each from the physical
model NVMe. First-token latency was 6.43 and 0.85 seconds respectively.
Do not attribute the first-request difference to filesystem caching alone:
both requests issued approximately 14,400 physical reads and used distinct
token sequences. Use matched restarts and longer workloads to discriminate
I/O latency, GPU warmup and kernel compilation. Machine-readable receipts
are under `control-decode-ab-Ywv6djb2` in the campaign scratch directory.

The matched explicit direct pread run measured 60.8 short-decode TPS.
It produced identical token IDs to io_uring for both 4,095-token C#
requests and matched the RAM-backed short natural stop. Both I/O backends
read the same physical NVMe byte counts. The warmed second request took
0.85 seconds to first token with either backend. The first io_uring
request coincided with in-inference Triton JIT warnings for the paged
QSA and index expansion kernels. The pread run reused the existing
kernel cache. The 6.43-second first io_uring measurement therefore is
confounded by compilation and cannot be attributed to the reader.

### 32K capacity and host KV restore

With direct io_uring Engram, graph mode and one native MTP token, TP2
completed two simultaneous 32,512-token C# requests with 32 output tokens
each. TTFT was 7.94 and 11.11 seconds. Across the two-request 8K and 32K
trials, the preemption counter did not increase. Peak container memory
was 10.4 GiB, with zero swap or OOM events. Receipts are under
`capacity-io_uring-32k-hUFwLDQX`.

A separate loopback-only runtime allocated a 4 GiB native host KV pool.
After the local GPU prefix cache was explicitly reset with the host cache
retained, a 12,288-token repeat produced identical token IDs and recorded
10,560 external prefix-hit tokens and 240,869,376 bytes loaded from host.
That validates one serialized restore with QSA/GDN, FP8 KV and MTP active.

Concurrent restore is unresolved. Two requests with the same 12,288-token
prefix and distinct suffixes were compared against a cold run with the same
two requests submitted concurrently. Only one host load was observed
(10,560 external hit tokens), and neither generation matched its cold
counterpart token-for-token. The cold run had zero external hits. A first
run with serialized cold references also had a mismatch. These negative
receipts are under `hostkv-restore-KwKDIaCw`. Repeat no-host-KV concurrent
controls, then isolate restored cache groups and scheduling before enabling
host KV in a qualified profile. The prefill-overlap candidate excludes
host KV so the experiments can be interpreted separately.

### Prefill overlap decision

The ROCm adaptation of #66941 predicted the next scheduler prefill chunk
and reused the shared staged-read path. The optional test image
`sha256:909e947196d224483d3aa5397a4a7b0954bf80ce2ddf2f21a1dd6cd50e16c492`
passed smoke and matched all four output token sequences in the two-request
8K and 32K probes with FP8 KV, graphs, one MTP token and io_uring. The
comparison held host KV off and reused the warm kernel cache.

| Context | TTFT without overlap (s) | TTFT with overlap (s) | Physical reads without / with (MiB) |
| --- | --- | --- | --- |
| 8K | 2.18 / 3.45 | 2.15 / 3.41 | 216 / 291 |
| 32K | 7.96 / 11.10 | 7.88 / 11.01 | 656 / 981 |

The sub-50 ms 8K improvement and sub-100 ms 32K improvement are single-pair
observations. Physical reads increased by 35% and 50%. The current evidence
does not justify integrating overlap into the candidate. Preserve the
prototype and warm comparison under `capacity-io_uring-overlap-32k-hjohIZXp`
and `capacity-io_uring-no-overlap-warm-Rk1IBrTJ`. Reconsider only with an
implementation that can account for predicted rows that are read but not
reused and a matched workload showing a material gain.
[Matched overlap measurements](../../benchmarks/results/20261204-qwen4-candidate/engram-prefill-overlap-comparison.json).

### 64K capacity and structured-output packaging

The direct io_uring Engram control with 2.5 GiB of FP8 KV per rank,
two admitted sequences and native one-token MTP completed two concurrent
65,024-token prompts, each with 32 generated tokens. TTFT was 27.34 and
37.20 seconds with no preemptions, container swap or OOM events. Peak
container memory was 10.1 GiB. The first test attempt was rejected by
the tokenization endpoint because the untokenized harness input was
too long; the retry tokenized in bounded chunks and submitted exact
token counts. Results are under `capacity-io_uring-64k-retry-fEt0QkXW`.

On the same 64K profile the warmed short-decode median was 105.2 TPS
across three runs. This is an operating observation, with a different
context and graph capture profile from the earlier 8K comparison.
Do not attribute the gain to a single setting without a matched test.

The isolated Engram plus XGrammar image
`sha256:26a0a2295bfa3ff9f5c95410db3c7b84e4e12b1acb27f6de7cddc554e60a5cdf`
installs the existing request-local whitespace patch using the pinned
runtime's Python 3.14 package path. The installed-image gate passed
interleaved schema and open-object requests, Unicode escapes, and EOS
termination. This is the focused Qwen4 image layer. Other applicable
Radiance runtime overlays and full upgrade gates still require qualification.

### Reproduce the integrated source build

Use the pinned upstream checkout and a new scratch context. The preparation
script verifies the imported patch digest, archives the exact upstream
revision, applies the disk reader and existing structured-output fix, and
bounds native compilation to two jobs. It leaves the source checkout intact.

```bash
bash upstream/vllm-qwen4-engram/prepare-source.sh "$VLLM_SOURCE" "$QWEN4_CONTEXT"
cd "$QWEN4_CONTEXT"
base=vllm/vllm-openai-rocm@sha256:e5babe13cc8ac4e094e86137090864bef6a7f6d32330d54e7d82a8011dde8654
STACK_IMAGE="$base" RUNTIME="$base" CI_ARCH=gfx1201 \
  VLLM_VERSION=0.34.1rc1.dev0+g937ab3837 TAG=radiance-control:qwen4-integrated \
  docker buildx bake --builder qwen4-qualification -f docker/docker-bake-rocm.hcl \
  vllm-openai --set vllm-openai.args.ARCH=gfx1201 --progress=plain --load
```

This source preparation was verified against the experimental reader and
XGrammar layers. The resulting build is a qualification image. Production
Radiance retains its separate stack ledger and release gates.

### Legacy overlay source compatibility

The release overlay audit ran inside the exact Qwen4 candidate image,
against the pinned prepared source and the image's installed AITER,
Triton, Transformers and Torch sources. Of 37 scripts in the release
Dockerfile loop, 23 exited successfully on first application and 14
failed. Modified vLLM Python sources had zero syntax errors. A successful
source audit is only evidence of patch application.

The remaining drift includes skinny GEMM, GDN prefill, MTP, sampling,
Quark, and the KV group, lifecycle and restore contracts. The legacy
XGrammar invocation also failed because it defaults to a Python 3.12
install path. The Qwen4 build invokes its explicit source-root path,
which passed the installed contract and live probe. Preserve the other
guards while assessing native replacements and overlap with existing
Radiance behavior. This does not qualify the legacy release stack on
the candidate base. Receipt: `qwen4-stack-overlay-audit-CJeGcyoL`.

The shared release audit passed the installed draft-head, FP8 KV
calibration, TunableOp manifest and DFlash noise checks. The independent
legacy R4D attention and HIP GDN extreme decay gates require modules from
the legacy release image. The standalone Qwen4 image ships native QSA and
GDN and has separate numerical and serving gates for those paths.

The registered LFM3 native convolution suite passed 324/326 in the Qwen4
image. Both failures were BF16 width-7 prefill with 4,096 channels and
4,096 tokens, bias and SiLU. The legacy image passed both witness tests.
The candidate passed both when the reference kept grouped convolution and
SiLU in FP32 and rounded once at BF16 output, with the same state checks
and tolerances. This isolates sensitivity to the reference rounding
boundary. Keep the original release gate in place pending resolution.
The Qwen4 checkpoint uses width 4 for both convolution configurations.
[Shared release audit](../../benchmarks/results/20261204-qwen4-candidate/shared-release-gate-audit.json).

Installed source comparison identified the missing legacy correction.
The legacy forward and update Triton kernels cast width-7 operands to
FP32 before multiplying. The pinned upstream kernels omitted those casts.
The native runtime recipe now applies the existing width-specific
correction after verifying both function fingerprints. Width-4 arithmetic
is preserved. Rebuilding the pinned recipe changed only the convolution
file in the inspected vLLM, Transformers and XGrammar source inventory.
The resulting image passed the unchanged native suite at 326/326.
[Rebuilt image and regression receipt](../../benchmarks/results/20261204-qwen4-candidate/lfm3-native-precision-image.json).


Use the following evidence before retiring or porting the remaining
overlays in a unified stack upgrade.

| Legacy overlays | Pinned upstream behavior | Evidence still required |
| --- | --- | --- |
| Skinny GEMM | The installed ROCm dispatcher uses SWMMAC for 5–8 BF16 activation rows. With AITER disabled, all five measured legacy shapes use the torch GEMM path at 9, 16, and 64 rows. The Radiance table includes those sizes when the library supports them. [Installed dispatch audit](../../benchmarks/results/20261204-qwen4-candidate/skinny-dispatch-audit.json). | Compare exact outputs and latency across the overlap and uncovered row counts on gfx1201 before retiring the local route. |
| GDN AITER prefill | Qwen4 selected native Triton/FLA. The legacy HIP overlay targets a separate backend and its scheduling anchor matched three sites. | Qualify the corresponding legacy profile before changing the route or porting the overlay. |
| MTP loopbreak and dynamic width | The native fixed-width MTP3 candidate passed targeted serving gates. The installed scheduler also offers a batch-size lookup, but dispatches one width for the entire scheduled batch. The installed configuration documents confidence-based adaptive verification for DSpark. See the [installed-source receipt](../../benchmarks/results/20261204-qwen4-candidate/native-spec-width-source.json). | Treat batch-size scheduling as a distinct option. Retain the legacy policy until per-request proposal widths, early termination, empty drafts and fixed-width fallback pass on the legacy workload. |
| Composite top-k | The upstream dispatcher uses its native Triton route when the vocabulary is supported. It no longer receives Radiance's CPU mirror bound. | Measure exact masks and small-k cost at the production vocabulary and rejection batch sizes before choosing either dispatch. |
| Quark MXFP4 dense and expert dispatch, BF16 MTP | The Qwen4 FP8 checkpoint does not exercise these Quark paths. The exact !56 build validates the existing release stack. | Repeat installed Quark dispatch, oracle, and stock/native TP2 comparisons on the new stack before declaring preservation. |
| KV group sizing, host registration, lifecycle and restore | The planner uses per-layer manager policies. The native allocator and serialized connector restore checks passed in the candidate image. | Verify lifecycle and rollback semantics, shared-region registration and exact concurrent restore on the new stack. |

The Transformers filter drift was a guarded placement change. Later
Transformers releases register two more template globals after the previous
anchor. The compatibility patch now matches the common registration block
and leaves both additional globals intact. The second application was
a no-op. All nine history tests passed with the patched module mounted into
the Qwen4 image and with the original production image's installed compiler.
The test now relies on the installed filter instead of injecting it.
Receipts: `qwen4-transformers-history-m4UuN9wD` and
`qwen4-packaged-history-fCHrkssi`.

The downstream runtime stage packages the guarded filter without rebuilding
native kernels. Prepare the runtime build context from the exact output of
`prepare-source.sh` and retain the relative-path digests it prints.

```bash
bash upstream/vllm-qwen4-engram/prepare-runtime.sh "$QWEN4_CONTEXT" "$RUNTIME_CONTEXT" \
  > "$RUN_ROOT/runtime-context.sha256"
```

The helper rejects an older prepared reader module before creating the
runtime context. Verify the local base tag against the recorded
source-built image ID before using
it as `QWEN4_SOURCE_IMAGE`. Use the local Docker builder, `--network none`
and `--pull=false`, then record the resulting image ID.

The earlier history-only image `sha256:21744b38ed8d5a18346f971c9c80da6be02dd4be2e988d3a317b5ebe1f6eb405`
adds one layer and preserves the source image's entrypoint and command.
The installed compiler passed all nine tool-history cases without a
module mount, and installed XGrammar passed the paired whitespace and
termination contract. The exact assembled image also started on both
R9700s, passed the live default and request-local compact JSON checks,
passed 30 of 30 sampled tool-schema requests, and passed all 40
streaming and non-streaming open-object cases. The qualification runner
restarted the known-good parent after the checks.
Receipt: `qwen4-packaged-history-live-tfDxKnXZ`.

### Integrated 128K and tool behavior

The layered Engram plus XGrammar image served two sequential 130,048-token
C# prompts, returning 32 output tokens each. TTFT was 34.21 and 30.14 seconds.
The tests observed no preemptions, container swap, or OOM events. Peak
container memory was 10.5 GiB and each request read about 1.63 GiB from
the model NVMe. This establishes one sequential operating point only.
The live request-local XGrammar probe passed both compact queries, and the
full open-object wire gate passed 40 of 40 cases. Evidence is under
`capacity-io_uring-128k-integrated-g9R14ReS` and
`qwen4-integrated-tool-gates-t12dgUT3`.

The sampled tool-schema gate initially failed all 30 requests at admission:
its unchanged fixture sends reasoning effort medium, while the native
Qwen4 tokenizer accepts low, high, xhigh and off. One explicit low request
and one explicit high request each returned a valid click for the expected
ref. The next matched run preserves the fixture and uses the existing
server-level Qwen4 map for minimal to low, medium to low, and max to xhigh.
Higher native levels and off are left to the renderer. The mapped profile
still needs the unchanged sampled gate to pass.

The unchanged medium-effort fixture passed all 30 sampled attempts after
adding the following serving option to the Qwen4 profile:

```bash
--reasoning-effort-map '{"minimal":"low","medium":"low","max":"xhigh"}'
```

This is a Qwen4 profile choice and preserves the explicit native low,
high, and xhigh levels. The renderer handles none as off. Results are in
`qwen4-medium-map-gate-8yZdCo8R/tool-schema`.

The benchmark environment's editable BetterBench install referred to
an inaccessible legacy source path. Use the authorized scratch checkout
of BetterBench commit `575cc3925bac922d6ad4a39e62502673799979d9` as
both `PYTHONPATH` and `BETTERBENCH_ROOT` with the existing host venv. The
verified CLI reports 0.2.2. This leaves the shared venv intact.

### Standalone qualification profile

Use `docker-compose.qwen4.example.yml` in a separate Compose project.
Set `QWEN4_IMAGE` to the verified local image, `QWEN4_MODEL_DIR` to
the verified checkpoint, and `QWEN4_RENDER0` and `QWEN4_RENDER1` to
the R9700 render nodes verified by PCI address. The example publishes
on loopback, bounds container memory at 44 GiB with no container swap,
and defaults to 32K context with two admitted sequences.

Set `QWEN4_ENGRAM_CONFIG` explicitly:

- RAM: `{"cpu_offload":true}`
- Buffered disk: `{"disk_offload":true,"disk_offload_reader":"buffered"}`
- Direct pread: `{"disk_offload":true,"disk_offload_reader":"pread"}`
- Direct io_uring: `{"disk_offload":true,"disk_offload_reader":"io_uring"}`

Set `QWEN4_SECCOMP_PROFILE` to the matching Docker default profile for
RAM, buffered disk, or pread. For io_uring, generate a scoped extension
from the default-deny profile shipped with the installed Docker release:

```bash
python3 upstream/vllm-qwen4-engram/make-io-uring-seccomp.py \
  "$DOCKER_DEFAULT_SECCOMP" "$QWEN4_SECCOMP_PROFILE"
docker compose -p qwen4-qualification -f docker-compose.qwen4.example.yml config
```

The generator adds only io_uring setup, enter and register. Check the
worker startup log for the actual selected reader. The profile was rendered
on ai-deploy and the seccomp extension matched the policy used in live runs.
The qualification runs used direct Docker launches. Keep host KV disabled
while the concurrent restore investigation remains open.

For the 128K recovery-image reproduction, use context 131072, 16
admitted sequences, prefill budget 6144, graph capture sizes
`[1,2,4,8,16,32,64]`, and MTP depth 3. Enable the same peer IPC
settings used in the dual-R9700 tests and the native Int64 compatibility
switch. Use `cpu_offload:true` and `disk_offload:true` in the Engram
configuration with the explicit `io_uring` reader. General model weight
offload remains zero through the Compose command.

The recovery image's rendered inference options, devices, memory limits
and seccomp policy match the live tool test. The Compose example uses a
named cache volume. The comparison also verified the stopped production
container and rollback image IDs. No production startup was required.
Receipt: `qwen4-recovery-deployment-render-DRaqNRQ1`.

### Source-built image and GDN resume

The normal pinned ROCm bake recipe built the integrated source image
`sha256:d08e2271326f6870d62d304e7eedd63b50bad004494b4473135ef1e1c6f4db1f`.
The packaged image passed both 24-case reader profiles, the request-local
XGrammar CPU gate, the live compact JSON probe, the unchanged sampled
tool-schema gate (30 of 30), and the open-object wire gate (40 of 40).
See `qwen4-integrated-source-live-B2wCNEIB`.

RCCL reported mode 2 on both ranks with `NCCL_GRAPH_MIXING_SUPPORT=1`.
The profile passed 18 requests at concurrency two across distinct 8K and
32K prompts, with zero preemptions, container swap or OOM events.
This was a replay stability check while the separate RDNA4 image built,
so its latency is not a performance comparison.

The real GDN live gate then passed all three cases with 2,112-token blocks,
a 6,144-token prefill budget, direct Engram, FP8 KV, graph execution and
one MTP token. Each resumed request reused exactly 4,224 GPU prefix tokens,
crossed two blocks in one scheduled step, and matched the cold token IDs,
text and finish reason. This gate did not use host KV. The receipt is
`qwen4-gdn-prefix-jdRPIJkm/gdn-prefix-resume.json`.

### PCIe collectives and long-context retrieval

The source-built image recovered distinct embedded configuration codes
at 65,024 and 130,048 input tokens, at offsets 26,021 and 91,045 tokens.
Both emitted the exact code on the first line and then continued with
question text. These probes demonstrate long-context retrieval under
native QSA with FP8 KV and direct Engram. Exact whole-response format
remains a separate requirement.
Receipt: `qwen4-qsa-long-retrieval-gkWrSMB6`.

The image inherited `HSA_ENABLE_IPC_MODE_LEGACY=1`, while ai-deploy
uses the in-tree amdgpu driver. Direct RCCL peer transport failed at
`hipIpcGetMemHandle` even with fine-grain PCIe enabled. With the
legacy flag set to zero and fine-grain PCIe enabled, both R9700s used
`P2P/IPC` and passed the exact eager and graph replay all-reduce checks.
At the 4 KiB test payload, median graph replay was about 15 µs over
peer IPC versus 23 µs over shared memory. This was a small functional
probe with the inference engine resident and no active requests.
See [vLLM issue 61055](https://github.com/vllm-project/vllm/issues/61055)
and the `rccl-transport-probe-hLvRC7ME` and `rccl-dmabuf-probe-N2Jbqry5`
receipts.

The same peer transport settings then passed the full Qwen4 startup smoke,
all three GDN multi-block resume cases, and the compact JSON probe. To
try the peer qualification path on this host, set `QWEN4_NCCL_P2P_DISABLE=0`,
`QWEN4_HSA_FINE_GRAIN_PCIE=1` and `QWEN4_HSA_LEGACY_IPC=0` in the standalone
profile. Its conservative transport stays shared memory. Confirm that the
worker logs select direct peer IPC. Peer performance and longer replay
qualification remain separate from this smoke. Receipt:
`qwen4-pcie-ipc-live-a73hGLme`.

### Native three-token MTP comparison

With the same source-built image, TP2 peer IPC, direct Engram and graph
profile, median short streamed decode increased from 61.6 TPS with one
native draft token to 84.4 TPS with three. The normal-EOS output IDs
matched. Acceptance changed from 166/213 to 237/441; the increase in
accepted tokens per verification outweighed the lower acceptance fraction
in this workload. A separate !56 build was active during both arms. This
comparison does not establish the overall performance envelope.

Three-token MTP increased the recurrent cache block size from 2,112 to
2,176. The first GDN replay compared equal text but correctly failed its
geometry assertions with stale 2,112-token inputs. The rerun with the
observed block size and the same 6,144-token prefill budget passed all
three exact cases, each with 4,352 cached tokens and one multi-block step.
Receipts are `qwen4-native-mtp3-Ba7EtHEB` and
`qwen4-mtp3-gdn-2176-ZGmv3WSx`.

The pinned BetterBench code/JSON probe on one-token MTP and direct PCIe
measured 79.4 TPS weighted single-stream decode and 132.0 TPS aggregate
at concurrency two. This was a small targeted run while the separate
!56 build was active, with no increase in preemptions. Receipt:
`qwen4-pcie-betterbench-probe-QUsg704W`.

The repository source-only PR suite passed all 25 automatic gates. The
first attempt discovered unrelated vLLM 0.22.1 from the benchmark venv,
so the logged rerun used system Python with no installed vLLM. Installed
Qwen4 behavior has its own source-built image and live receipts.

### Wider admission probes

Direct io_uring, native peer IPC, graph mode 2 and three-token MTP were
held fixed. The 8- and 16-sequence profiles used 2.5 GiB FP8 KV per rank
and a 6,144-token prefill budget. The caps were admission limits, and
each request generated 32 tokens. The concurrent requests used distinct
fixture prefixes. All waves finished with zero measured preemptions.

| Input per request | Requests submitted | Peak sampled running | TTFT range |
| --- | ---: | ---: | --- |
| 32,512 tokens | 4 | 3 | 8.50–30.58 s |
| 8,192 tokens | 8 | 8 | 1.55–13.03 s |
| 8,192 tokens | 16 | 8 | 1.52–25.63 s |
| 130,048 tokens | 2 | 2 | 26.08–51.70 s |

The 16-request sample demonstrates burst handling with queueing.
These are bounded runs while the separate RDNA4 source build was active.
Receipts: `qwen4-capacity-c8-TYxSU8xp` and
`qwen4-capacity-c16-mFUO9RMF`.

The standalone profile exposes `QWEN4_MAX_NUM_SEQS`,
`QWEN4_PREFILL_BUDGET`, `QWEN4_MTP_TOKENS`, and the list
`QWEN4_GRAPH_CAPTURE_SIZES` for controlled comparisons. The wide
profiles used MTP 3 and capture sizes `[1,2,4,8,16,32]` for eight
sequences or `[1,2,4,8,16,32,64]` for sixteen.

### Buffered and direct Engram under a measured cold start

With the same source-built image, peer IPC, MTP 3, FP8 KV and graph
profile, four 16,384-token prompts completed with identical output
tokens in all three arms. Distinct prefix-cache salts kept vLLM prefix
reuse from masking file reads. The cold buffered arm followed
`POSIX_FADV_DONTNEED` on whole pages contained within the Engram tensor
ranges only, with no global cache drop. Sampled Engram residency fell from
120/640 to 1/640 pages before that arm.

| Arm | Physical model-device reads | First / last TTFT |
| --- | ---: | ---: |
| Direct io_uring | 510.73 MiB | 3.49 / 12.81 s |
| Buffered, after file-range eviction | 41.03 MiB | 3.45 / 12.68 s |
| Buffered, repeated workload | 0.34 MiB | 3.42 / 12.65 s |

Buffered I/O had much lower physical read traffic in this measured wave
and similar latency. Direct I/O previously showed lower container memory;
the two placements remain useful under different host-memory and storage
constraints. The repeat warmed the tested access pattern, not the whole
Engram table. This was a single wave per arm with the separate RDNA4 build
active. Raw receipts are under `engram-buffered-filecache-Dp25Yv4O`.

The follow-up negative control ran the same distinct-suffix prompts with
host KV disabled, unique GPU cache salts, and the direct Engram, MTP 3,
peer-IPC profile. The two concurrent repetitions differed for both
prompts; one also changed the requested identifier. Receipt:
`qwen4-no-hostkv-determinism-H032CYV1`.

A second no-host control recorded five token log probabilities per
position. Two serial trials produced identical token IDs. Three of eight
responses submitted in pairs diverged from the serial reference. One
changed the leading token from `Timestamp` to `Answer`; the margin
between those tokens swung by 1.875 log-probability points. Another
output introduced an unrequested `Summary` identifier after initially
emitting `Key`. Fresh salts and per-response cache details confirmed no
prefix reuse. The test aligned request submission, but did not force
identical scheduler batch composition. This establishes concurrent
variation without host restore. The connector's own concurrent
equivalence is still open. Receipt: `qwen4-batch-logprob-aQY0LfN6`.

The same fresh-salt diagnostic on the packaged non-speculative image
reproduced one of eight concurrent divergences. Both serial repeats
matched each other. Both serial outputs also matched the MTP3 arm's
token IDs. In the divergent pair, the `Timestamp` versus `Answer`
margin shifted by 3.94 log-probability points at the second token.
This rules out both MTP and host KV as prerequisites for the observed
drift. The next runtime discriminator is eager versus graph execution
with the same non-speculative workload and explicit schedule evidence.
Receipt: `qwen4-nonspec-concurrent-control-1QPtfjQq`.

A matched non-speculative eager/graph run used the same packaged image,
TP2, direct io_uring, fresh salts, and no host KV. Both arms' initial
serial outputs matched. Graph diverged in two of eight paired responses
and one of eight fresh-prefill replays. Eager diverged in four of eight
paired responses, one of the two serial-repeat responses, and two of
eight fresh-prefill replays. Scheduler iteration receipts confirmed each
paired trial reached two concurrent context requests and two concurrent
generation requests. Thus graph execution and concurrent submission are
not prerequisites for a mismatch. A difference can occur when the same
generated prefix is rebuilt through fresh prefill. This narrows the
investigation to target execution paths and request-state handling, but
does not isolate a numerical kernel or a scheduler defect.
Receipt: `qwen4-eager-graph-drift-T79bl1cK/summary.json`.

Run `python tools/radiance.py test qwen4` to select the common CPU checks
and the Qwen4-specific installed-image and live gates. For the reader test,
mount the prepared upstream test directory as `QWEN4_VLLM_TESTS` inside
the built image, provide a writable test temp directory, and run with
`QWEN4_READER_BACKEND=pread` under default Docker seccomp and
`QWEN4_READER_BACKEND=io_uring` under the scoped profile. The test requires
the expected backend before running the upstream byte-level cases.

The separate Engram graph-replay gate compares staged rows with a
resident table after changing input IDs between replays. Run buffered,
pread and io_uring each in a fresh process. The span reader is a
process-wide singleton: selecting pread in one case leaves it active
for all later cases in that process. The first mixed-process graph
run passed buffered and pread for BF16 and FP8, plus two pinned-RAM
cases. Its two io_uring cases failed during reader initialization,
before graph capture. In a fresh process with the scoped seccomp
profile, both io_uring cases passed on an R9700. Each replay read the
updated staged rows and matched the resident result byte for byte.
Receipt: `qwen4-engram-io_uring-graph-isolated-y6lqfLww`.

Explicit pread and io_uring now both fail if the process-wide direct
reader reports the other backend. The prior code checked this only for
io_uring. Auto still accepts the reader's choice and retains the
buffered fallback. Both negative cases passed with the updated module
mounted in the assembled image. The initial check exercised the source change before packaging. Receipt: `qwen4-reader-contract-cpu-ZXMWxCTJ`.
Receipts: `qwen4-engram-graph-reader-oracle-Hv9qsv2r` and
`qwen4-reader-graph-permanent-ZMLPxpsV`.

### Installed GPU numerical oracles

The candidate image passed 10 of 10 selected QSA FP8 reference and
construction cases on one gfx1201 device, with zero skips. The numerical
cases include paged single-query and multi-query decode and compare
against a reference implementation. Live TP2 retrieval is a separate gate.
Receipt: `qwen4-qsa-oracle-kzm3wF4S/qsa.log`.

For the separate Triton GDN numerical gate, stage the upstream test's
pinned `Qwen/Qwen3.5-0.8B` config at revision
`2fc06364715b967f1860aea9cf38778875588b17` in a Hugging Face snapshot
cache. Its `config.json` SHA-256 is
`b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204`.
Mount the cache read-only and set `HF_HUB_CACHE` to its container path,
with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. The case constructs
model configuration and checks an independent token-wise recurrence.
No checkpoint weights are needed. With the pinned config available
offline, all three selected Triton tests passed on gfx1201 with zero
skips. They covered ragged BF16 state, ragged FP32 state, and correlated
keys, including final-state tolerances, output buffer boundaries and
preservation of the initial state. The original attempt without the
fixture timed out and provides no numerical result.
Receipt: `qwen4-gdn-offline-ZImLznE2/gdn.log`.

All 16 automatic CPU checks selected by the release plan also passed at
Radiance commit `22f9ae5`. Hardware and installed-image checks use their
own recorded evidence. Receipt: `qwen4-release-cpu-B1rwCNr2`.

### Measured host KV allocation boundary

With the 12 GiB native host KV pool, peer IPC, FP8 KV, MTP 3 and direct
io_uring Engram, the container peaked at 27.1 GiB with zero swap and
zero OOM events. The serialized check reloaded 10,880 host prefix tokens
and matched the original token IDs. One of two concurrent restored
responses differed from the cold reference, independently of the
no-host variation observed earlier.

The matched RAM Engram arm hit the same 44 GiB no-swap container limit
during startup and did not serve requests. Docker recorded exit 137 and
`OOMKilled=true`. The kernel log identified a container memory-cgroup
OOM; the rollback endpoint restarted. Thus 12 GiB is a demonstrated
segmented host-prefix pool with direct Engram on this machine, whereas
RAM Engram plus that pool failed within the tested memory envelope.
It does not increase active GPU context capacity by 12 GiB. Receipts:
`qwen4-hostkv-12g-hGoU931J` and `qwen4-hostkv-ram-12g-tPlmM6gv`.

The RAM-backed arm with an 8 GiB host pool started and passed the same
serialized 12,288-token prompt check. It restored 10,880 tokens and
236.67 MiB from host KV, reproduced all 32 output token IDs, and recorded
zero request preemptions. The cgroup reached its 44 GiB cap and logged
14,398 limit hits, with zero cgroup OOM events and zero cgroup swap at
the final sample. Available system memory at that sample was 11.4 GiB.
This establishes serialized feasibility for the 8 GiB RAM-backed arm.
Sustained concurrent host KV correctness and headroom remain open.
Receipt: `qwen4-hostkv-ram-8g-goH6emb3`.

### GPU kernel profiling

The immutable host scratch run `qwen4-profile-rocm-2AzzryaT` contains
the profiler requests, compressed per-rank traces and `summary.json`.
The source-built image ran TP2 with graph replay, MTP3, PCIe IPC
collectives and direct asynchronous Engram. The bounded trace window
covered warmed single-stream C# decode and a separate 8,192-token input.
These are per-rank kernel durations, not application latency or a sum
across both GPUs.

| Kernel family | Decode rank 0 / 1 (ms) | Prefill rank 0 / 1 (ms) |
| --- | ---: | ---: |
| Total recorded GPU events | 384 / 428 | 3,429 / 3,451 |
| QSA | 8 / 9 | 1,585 / 1,589 |
| RCCL and other collectives | 63 / 130 | 423 / 458 |
| GDN | 9 / 8 | 36 / 35 |
| MoE | 72 / 71 | 314 / 313 |

Several BF16 `wvSplitK_hf_sml_` projection variants were among the
largest decode events on both ranks. The difference in RCCL kernel
durations between ranks may include synchronization wait. These traces
do not independently quantify Engram lookup latency. The prefill trace
points to QSA as the largest GPU kernel cost for this workload.

### Matched skinny-GEMM diagnostic

Starting from the direct io_uring TP2 MTP3 candidate, a second container
changed only `VLLM_ROCM_USE_SKINNY_GEMM=0`. Both arms used the same source
image and one warmup followed by three repetitions of the same short
C# completions request. Median streamed output TPS was 73.67 with the
default dispatch and 57.56 with skinny GEMM disabled, a 21.9% decrease.
All four forced-length completions agreed exactly within each arm.
The two arms diverged at output token 2. In the natural-stop check, the
default returned EOS after 60 output tokens and the alternate reached
the 64-token length cap. These observations establish a numerical and
behavioral difference for this prompt. They do not establish a broader
quality ranking. Retain the original dispatch and reject this broad
toggle as a performance improvement. Receipt: `qwen4-skinny-ab-FMLMTmpY`.

### Integrated decode performance investigation

The matched BetterBench coding replay used the pinned harness revision
`575cc3925bac922d6ad4a39e62502673799979d9`, the same corpus and greedy
settings, two warmup requests, and eight measured requests across four
coding prompts per arm. Server counters agreed at 5,800 generated tokens
and 2,285 speculative drafts, including warmup. Decode times below are
server histogram sums across that same interval.

| Image or configuration | Median measured decode TPS | Server decode time |
| --- | ---: | ---: |
| Parent | 105.6 | 56.41 s |
| Empty-tool recovery | 119.2 | 53.07 s |
| Structured-output package before Quark compatibility | 85.1 | 68.54 s |
| Integrated | 76.7 | 75.86 s |
| Integrated with the existing StillDeadcode FP8 MoE table | 79.7 | 73.08 s |

Each image was started separately. The empty-tool result illustrates
run-to-run variation. Image-layer comparisons identify where a difference
was observed and do not establish which source change caused it. The tuned
MoE replay loaded the tracked R9700 configuration from `ed4790b` through
a read-only mount. The existing Dockerfile already packages that table.
The experimental derivative images used for this comparison lacked it.

The paired GPU profile used a fixed 96-token C# completion and an identical
output token sequence across the control and integrated images. Median
unprofiled request time rose from 1.185 s to 1.374 s. The two traces showed
more HIP stream synchronization and different collective waits by rank.
An integrated-image replay with pinned RAM Engram reached 1.397 s, with
identical tokens, while swapping the two physical GPUs reached 1.375 s.
The rank with the largest collective duration remained TP rank 0 after
the swap. This narrows the short-decode investigation without proving
why the ranks arrive at collectives at different times.

The immutable run directories, image IDs, configuration metadata, and
trace fingerprints are recorded in the
[2026-12-04 candidate receipts](../../benchmarks/results/20261204-qwen4-candidate/).
For the GPU probe, use the recorded standalone profile with
`--profiler-config` selecting the Torch profiler and a writable trace
directory. Send the C# request from the recorded run script once to warm up,
then three times without profiling. Capture one request with a two-iteration
delay and a 20-iteration limit. Compare the two rank traces separately.
Collective kernel durations can include time waiting for the peer rank.

### Shared-memory RCCL comparison

Hold the integrated image, device order, Engram placement, context limits,
and MTP3 fixed and set `QWEN4_NCCL_P2P_DISABLE=1` to compare shared memory
against PCIe peer IPC. All four 96-token profile arms returned the same
token IDs. The median unprofiled times in seconds were:

| Image | Peer IPC | Shared memory |
| --- | ---: | ---: |
| Parent | 1.185 | 1.319 |
| Integrated | 1.374 | 1.315 |

On the eight-request coding replay, shared memory raised median decode
from 76.7 to 106.1 TPS on the integrated image. Request shapes, finish
reasons, and speculative counters agreed. The timing result depends on
the image and workload. The earlier 4 KiB all-reduce result alone would
have favored peer IPC.

On the shared-memory profile, cold start and restart passed, all three
GDN prefix-resume cases passed, and all six structured JSON checks and
12 native tool cases passed. Across both transports, the structured JSON
responses matched in text and non-EOS tokens. The 130,048-token cases
alternated between the two valid terminal EOS IDs while returning the
same content and normal stop. The sustained-load qualification is
tracked separately from these results.

Receipts: [profile matrix](../../benchmarks/results/20261204-qwen4-candidate/rccl-image-transport-matrix.json),
[coding replay](../../benchmarks/results/20261204-qwen4-candidate/integrated-shm-code-replay.json),
and [functional gates](../../benchmarks/results/20261204-qwen4-candidate/integrated-shm-functional-gates.json).

### Shared-memory operating envelope

The strict shared-memory soak passed 216
requests in 36 waves over 1225 seconds
with zero preemptions, container swap, or OOM. Peak container memory was
13.73 GiB, and sampled host available memory stayed above
40.46 GiB. It used the same integrated image,
TP2, FP8 device KV, direct io_uring Engram, MTP3, and prefill budget as
the peer-IPC soak. Concurrent host KV was disabled in both profiles.

| Input tokens per request | Submitted / peak active | Median TTFT | Median per-request decode TPS |
| --- | ---: | ---: | ---: |
| 8,192 | 16 / 8 | 15.19 s | 3.27 |
| 32,512 | 4 / 3 | 16.92 s | 4.08 |
| 65,024 | 2 / 2 | 19.60 s | 37.36 |
| 130,048 | 2 / 2 | 39.84 s | 34.89 |

For mixed contexts, median wave throughput was 1.7–3.2% lower with
shared memory. The focused coding replay gained 38% median decode
throughput. In the broader BetterBench replay, shared memory improved
coding from 78.8 to 83.1 decode TPS and concurrency-one aggregate output
from 88.5 to 107.4 TPS. Peer IPC led the weighted four-category
single-stream result at 83.9 versus 80.2 TPS and the concurrency-four
aggregate at 180.2 versus 172.4 TPS. The broader replay also passed all
40 open-object wire cases and all four XGrammar isolation cases.

Start with shared memory for interactive coding on ai-deploy. Peer IPC
remains an option when host transport checks pass and representative
workloads favor it. Keep the same model, KV budget, and admission limits
when comparing the two profiles.
[Broader BetterBench and wire receipts](../../benchmarks/results/20261204-qwen4-candidate/integrated-shm-release-gpu.json).

[Strict shared-memory soak and transport comparison](../../benchmarks/results/20261204-qwen4-candidate/integrated-shm-mixed-soak.json).

### Interactive C# capacity sweep

Two passes across the shapes below completed 80 requests with fresh
prefixes and zero preemptions, container swap, or OOM. Each request
returned up to 32 output tokens, so median decode rates describe short
responses under each prefill load. At concurrency one, each wave sends
two sequential requests.

| Input tokens | Submitted / peak active | Median TTFT | Median per-request decode TPS |
| --- | ---: | ---: | ---: |
| 8,192 | 1 / 1 | 1.56 s | 77.77 |
| 8,192 | 2 / 2 | 2.42 s | 42.94 |
| 8,192 | 4 / 4 | 4.94 s | 11.82 |
| 8,192 | 8 / 8 | 7.57 s | 5.25 |
| 8,192 | 16 / 8 | 14.07 s | 3.21 |
| 32,512 | 1 / 1 | 6.42 s | 78.01 |
| 32,512 | 2 / 2 | 10.04 s | 33.88 |
| 32,512 | 4 / 3 | 16.79 s | 3.93 |

For latency-sensitive C# work on this profile, begin with one or two
active requests. Higher admission limits allow queued requests, and
concurrent prefill materially increases time to first token.
[Capacity receipt](../../benchmarks/results/20261204-qwen4-candidate/integrated-shm-interactive-capacity.json).

### Mixed-context soak verifier

The width-7-corrected image passed 216 requests across 36 waves over
1,245 seconds. The strict verifier reported zero preemptions, memory limit
events, container swap, and OOM. Peak container memory was 13.83 GiB,
minimum sampled available host memory was 40.42 GiB, and the two GPUs
peaked at 82 and 83 °C hotspot. At 130,048 input tokens, two requests
ran concurrently with 40.35 s median TTFT and 33.87 median output tok/s
per active request. The 8K C16 and 32K C4 waves reached eight and three
active requests respectively.
[Final image soak evidence](../../benchmarks/results/20261204-qwen4-candidate/final-image-mixed-soak.json).


Run the same verifier used on ai-deploy against a completed candidate run.

```bash
python benchmarks/bin/check_qwen4_mixed_soak.py "$RUN_DIR/soak" \
  --exit-status "$RUN_DIR/exit-status.txt" --require-wave-time
```

The verifier requires complete passes across the four shapes, at least
1,200 seconds of workload, valid responses, zero preemptions, zero
container swap, and zero OOM events. It reports observed active concurrency,
TTFT, decode throughput, and wave throughput including prefill. Use
`--partial` only to inspect a running or failed attempt. The tracked
verifier accepted the archived 1,330-second zero-preemption run and rejected
the 1,315-second run with one preemption.

### Packaged candidate identities

The initial candidate manifest records the source build, model verification
and first runtime layer. Subsequent qualification is tied to the exact
image reported by each run. For `d1cc95b0c698`, see the
[CPU release gates](../../benchmarks/results/20261204-qwen4-candidate/packaged-release-cpu.json),
[restart, GDN and structured JSON checks](../../benchmarks/results/20261204-qwen4-candidate/packaged-restart-gdn-json.json),
[long-context tool checks](../../benchmarks/results/20261204-qwen4-candidate/packaged-long-context-tools.json),
and [live direct Engram activity](../../benchmarks/results/20261204-qwen4-candidate/packaged-engram-reader-activity.json).

Image `41a08452c3fe` adds the scoped Quark overlay on that packaged runtime.
Its [dispatch](../../benchmarks/results/20261204-qwen4-candidate/packaged-quark-dispatch.json),
[CPU qualification](../../benchmarks/results/20261204-qwen4-candidate/quark-integrated-cpu.json),
and [native KV restore](../../benchmarks/results/20261204-qwen4-candidate/quark-integrated-native-kv.json)
receipts record that exact image. The
[recipe rebuild comparison](../../benchmarks/results/20261204-qwen4-candidate/quark-runtime-recipe-rebuild.json)
records the distinct rebuild identity, matching configuration, and the
nine matching installed file hashes.

### Integrated candidate operating measurements

Image `41a08452c3fe` passed the strict soak with 240 requests across
40 waves in 1,330 seconds and zero preemptions, cgroup swap or OOM.
It used TP2, direct io_uring Engram, device FP8 KV with 2.5 GiB per GPU,
MTP3, and a 6,144-token prefill budget. Peak container memory was 16.60
GiB, and sampled host available memory stayed above 39.90 GiB.
[Integrated soak receipt](../../benchmarks/results/20261204-qwen4-candidate/quark-integrated-mixed-soak.json).

| Input tokens per request | Submitted per wave | Peak active | Median TTFT | Median per-request decode TPS |
| --- | ---: | ---: | ---: | ---: |
| 8,192 | 16 | 8 | 14.63 s | 3.43 |
| 32,512 | 4 | 3 | 16.59 s | 4.17 |
| 65,024 | 2 | 2 | 19.20 s | 37.64 |
| 130,048 | 2 | 2 | 38.91 s | 37.66 |

These are observed limits for the 32-output-token soak workload. The
predecessor image saw one preemption at 8K and 16 submitted requests.
The strict gate recorded that run as a failure. Concurrent host KV
requires separate exact restore evidence.
[Predecessor soak failure](../../benchmarks/results/20261204-qwen4-candidate/packaged-soak-preemption.json).

To reproduce the measured profile, use the integrated image and the
checkpoint, PCI render nodes, and scoped seccomp profile described above.
Apply these values in the Compose environment file. The 16-sequence
setting is an admission limit. Measured active concurrency is in the
table. The metrics replay additionally enabled prompt-token details and
iteration histogram boundaries at 4,351 and 6,144.

```dotenv
QWEN4_CONTEXT=131072
QWEN4_MAX_NUM_SEQS=16
QWEN4_PREFILL_BUDGET=6144
QWEN4_GRAPH_CAPTURE_SIZES=[1,2,4,8,16,32,64]
QWEN4_MTP_TOKENS=3
QWEN4_NCCL_P2P_DISABLE=0
QWEN4_HSA_FINE_GRAIN_PCIE=1
QWEN4_HSA_LEGACY_IPC=0
QWEN4_ENGRAM_CONFIG='{"cpu_offload":true,"disk_offload":true,"disk_offload_reader":"io_uring"}'
RADIANCE_QWEN_INT64_BOUND_COMPAT=1
QWEN4_KV_CACHE_BYTES=2684354560
```

### Operational candidate and rollback record

For the width-7-corrected image, use the rendered operational input in
the ai-deploy scratch receipt `qwen4-final-image-deployment-render-PwaaCwmL`.
It pins the exact local image ID, maps the two R9700 PCI render nodes,
and uses the same service settings as the final release-gate run apart
from the two benchmark telemetry options. The service binds loopback
and limits total container memory and swap accounting to 44 GiB with
no container swap allowance. The preserved production container and
both private inspect records agree on the rollback image.
[Final deployment render](../../benchmarks/results/20261204-qwen4-candidate/final-image-deployment-render.json).

These are the operational overrides for the rendered ai-deploy profile.
Supply the verified model directory, both PCI-mapped render devices and
the scoped seccomp file. The 16-sequence limit controls admission. The
actual simultaneous requests depend on prompt length and device KV
capacity.

```dotenv
QWEN4_IMAGE=sha256:dfeb412d023a1e25bdc2114464f33ac835baf30545b7bbd05c3d70907483c10c
QWEN4_ENGRAM_CONFIG='{"cpu_offload":true,"disk_offload":true,"disk_offload_reader":"io_uring"}'
QWEN4_CONTEXT=131072
QWEN4_MAX_NUM_SEQS=16
QWEN4_PREFILL_BUDGET=6144
QWEN4_MTP_TOKENS=3
QWEN4_NCCL_P2P_DISABLE=1
QWEN4_HSA_FINE_GRAIN_PCIE=1
QWEN4_HSA_LEGACY_IPC=0
RADIANCE_QWEN_INT64_BOUND_COMPAT=1
QWEN4_GDN_DECODE_KERNEL=triton
QWEN4_GDN_PACKED_RECURRENT_DECODE=0
QWEN4_COMPILATION_CONFIG='{"cudagraph_mode":"FULL_AND_PIECEWISE","backend":"eager","custom_ops":["all"],"cudagraph_capture_sizes":[1,2,4,8,16,32,64]}'
QWEN4_KV_CACHE_BYTES=2684354560
```

Render the isolated project's configuration before starting it. For a
different host, rebuild the pinned image, verify the checkpoint and GPU
mapping locally, and retain the resulting identity alongside the render.

```bash
docker compose --project-name qwen4-r9700 --env-file "$QWEN4_ENV" \
  -f docker-compose.qwen4.example.yml config
```


The ai-deploy scratch receipt `qwen4-operational-profile-g6IBE1Fh` contains
a rendered Compose configuration and input environment for the exact
source-built direct-io_uring image. The render was checked against the
running container's inference arguments, excluding the two benchmark
telemetry options for prompt-token details and histogram buckets. The
profile uses TP2 PCIe IPC, FP8 KV, MTP3, 131,072 maximum context, 16
maximum sequences, a 6,144-token prefill budget and a 44 GiB no-swap
container limit. The service binds to loopback. This verifies the
Compose render. The candidate previously ran through the equivalent
direct Docker launch.

Keep the original production container and image as the rollback
reference. The private `production-rollback` directory holds the original
Compose files, environment and inspect records. Before an authorized
promotion, verify the current container and digest against that receipt.
If rollback is required, stop the Qwen4 service to free both GPUs,
restart the preserved production container and verify health and a real
chat completion under the original service model name.

The later explicit-reader image also passed Compose rendering against its
exact image ID. The validation checked the two R9700 PCI render links,
private loopback bind, TP2, FP8 KV, zero general weight offload, peer IPC
controls, and the 44 GiB no-swap container limit. The preserved production
container still matches its recorded rollback image ID. This receipt
covers configuration rendering only. It did not start the Compose
service or promote the candidate.
Receipt: `qwen4-current-deployment-render-wxsMFV2t`.

### Repeated mixed-context capacity

The direct io_uring candidate completed eight waves across two identical
passes after restarting the service. Each request used a fresh cache salt
and returned 32 output tokens. Concurrency below is the submitted wave
size. Peak active sequences are observed scheduler samples.

| Input tokens | Submitted concurrency | Peak active | Completed across both passes | TTFT range |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 8 | 8 | 16 | 1.53–12.98 s |
| 32,512 | 4 | 3 | 8 | 6.52–25.73 s |
| 65,024 | 2 | 2 | 4 | 12.41–25.51 s |
| 130,048 | 2 | 2 | 4 | 25.74–51.46 s |

Scheduler preemptions stayed at zero. Container peak memory was 13.48 GiB,
with no recorded cgroup OOM, no limit hits and zero swap at the final sample.
Host available memory at the final sample was 40.1 GiB. GPU hotspot peaks
were 81 and 82 °C over the sampled portion. The separate RDNA4 build was
active. These waves establish repeatability at the tested points. They
do not establish an extended soak or qualify concurrent host KV.
Receipt: `qwen4-direct-mixed-capacity-XhY62ONh`.

### Matched BetterBench MTP reference

On the source-built parent image, TP2 graph execution with direct
io_uring Engram and FP8 KV, the paired BetterBench run changed native MTP3
to non-speculative decoding. The pinned BetterBench checkout used
greedy sampling, two passes per category, cold nonces, and code,
file editing, JSON, and reasoning prompts. The separate RDNA4 image
build was active across the comparison.

| Metric | MTP3 | Non-speculative |
| --- | ---: | ---: |
| Weighted single-stream decode | 90.6 tok/s | 51.9 tok/s |
| Aggregate output at C4 | 184.3 tok/s | 107.5 tok/s |
| C4 completed | 8/8 | 8/8 |
| Weighted single-stream TTFT median | 490 ms | 90 ms |
| C4 TTFT median | 1,080 ms | 1,238 ms |

MTP3 improved weighted single-stream decode by about 75% and C4
aggregate throughput by about 71% in this trial. The small sample shows
mixed TTFT behavior, including a slow MTP3 single-stream code sample.
The paired suite measures performance. Strict output equivalence remains
a separate qualification gate. Receipt: `qwen4-mtp-betterbench-ZxjjtLGv`.

### Integrated MTP output equivalence

On the exact integrated image and shared-memory RCCL profile, MTP3
raised weighted BetterBench median decode from 71.9 to 80.2 TPS.
The separate 96-token forced continuation differed after 59 matching
tokens. At that position the unmasked scores put EOS first in both
modes. A fresh replay with identical token IDs matched from the frozen
prefix, and the original prompt stopped after the same 60 tokens with
natural termination.

The short C# declaration prompt also reproduced a difference with
natural termination enabled. All three MTP3 runs switched to a
different continuation at output position 27, after the same valid
C# declaration. With graph execution, MTP1 matched MTP3 on all 12
runs in the natural-stop set and matched non-speculative output on
nine. In eager mode, MTP1 and the non-speculative reference returned
the same 13-token answer and normal stop on all three trials of the
short C# prompt. This does not pass the graph-mode equivalence gate.
Treat MTP throughput and application gate results as scoped evidence.

Receipts: [BetterBench and forced parity](../../benchmarks/results/20261204-qwen4-candidate/integrated-shm-mtp-reference.json),
[frozen-prefix replay](../../benchmarks/results/20261204-qwen4-candidate/integrated-shm-mtp-prefix-replay.json),
[natural stopping](../../benchmarks/results/20261204-qwen4-candidate/integrated-shm-mtp-natural-stop.json),
[one draft token](../../benchmarks/results/20261204-qwen4-candidate/integrated-shm-mtp1-natural-stop.json),
and [eager control](../../benchmarks/results/20261204-qwen4-candidate/integrated-shm-eager-mtp-parity.json).

With the eager compiler backend and FULL_AND_PIECEWISE graphs, the
matched BetterBench run measured 71.6, 70.1, and 90.2 weighted decode
TPS for no speculation, MTP1, and MTP3 respectively. MTP1 also trailed
the no-speculation control at C1 and C4 aggregate throughput. Both
speculative widths matched nine of 12 exact-output probes and
diverged at output position 81 on all three repetitions of the same
unconstrained JSON prompt. All profiles hit the length cap on that
prompt. This exactness failure is separate from schema-constrained
structured-output qualification. A single draft token did not resolve
the observed difference.
[Matched MTP1 receipt](../../benchmarks/results/20261204-qwen4-candidate/eager-backend-graph-mtp1-benchmark.json).

A matched Inductor control disabled IR torch wrapping explicitly and
kept all custom ops and FULL_AND_PIECEWISE graphs. Three of 12
non-speculative versus MTP3 probes matched exactly. The C# probes
diverged at positions 11 and 7, and unconstrained JSON at position 40
(zero-based), each in all three repetitions. Only arithmetic matched.
Both arms reached the length cap on the three prompt families that
differed. Disabling wrapping alone does not reproduce the eager
backend's parity improvement.
[IR-wrapping control](../../benchmarks/results/20261204-qwen4-candidate/inductor-ir-wrap-off-parity.json).

A fresh replay of the identical token prefix immediately before
each of the three Inductor mismatches produced 12/12 exact matches
between the two arms across one- and four-token continuations with
two repetitions each. The short C# replay selected the original MTP
token in both arms, while the other two prompts selected the original
non-speculative token. Thus the observed differences depend on how
the prefix was reached. Reconstructing it with prefill changes the
execution path, so this does not isolate the kernel or qualify live
decode equivalence.
[Frozen-prefix receipt](../../benchmarks/results/20261204-qwen4-candidate/inductor-ir-off-frozen-prefix.json).

With compilation and graphs disabled using enforce-eager, the 12
uninterrupted probes again matched in nine cases. Both C# prompts
and arithmetic matched on every repetition. Unconstrained JSON
diverged at position 81 on all three repetitions, with both arms
reaching 96 tokens. This reproduces the eager-compiler graph
profile's outcome without compilation or graph capture.
[Full eager control](../../benchmarks/results/20261204-qwen4-candidate/enforce-eager-live-parity.json).

The eager compiler backend with graphs passed a matched structured
output control using the same JSON prompt that diverged unconstrained.
With an explicit schema, all six pairs matched visible text, token IDs
including EOS, and the stop reason. Compact and flexible modes each
passed three repetitions. The existing request-local XGrammar whitespace
check passed four cases per arm. This qualifies the checked schema and
request isolation behavior while raw-output equivalence remains open.
[Matched structured-output receipt](../../benchmarks/results/20261204-qwen4-candidate/eager-graph-structured-mtp.json).

A scratch-only full-eager capture replicated both uninstrumented
outputs and inspected the target logits before sampling at the exact
JSON mismatch. After the same prefix and input token 328, no speculation
ranked token 2034 above 3494 (21.375 versus 21.25). The corresponding
MTP3 target row ranked 3494 above 2034 (21.375 versus 20.75). This row
produced the bonus token after all three draft tokens were accepted.
Both samplers selected their target argmax. For this witness, the
ranking has already flipped before verification output selection.
The trace does not identify which target execution stage caused it.
[Target logit witness](../../benchmarks/results/20261204-qwen4-candidate/eager-mtp-target-logit-witness.json).

Reprojecting each captured witness row independently preserved its
original top-three token IDs and logits exactly. The target hidden
state already differed before the vocabulary projection: 2,025 of
2,048 elements, 2.125 maximum absolute difference, and 0.11469
relative L2. Both instrumented runs reproduced their original token
streams and finish reasons. For this position the output projection's
batch shape does not explain the ranking change. The size of the hidden
difference warrants investigating the decoder states leading to it.
[Independent head projection](../../benchmarks/results/20261204-qwen4-candidate/eager-mtp-head-row-replay.json).

A layer trace of the same JSON position compared all 240 target
snapshots across both ranks. Layer 0 and layer 1 input matched
bit for bit. The first measured difference on both ranks was layer 1
attention output, with 540 changed elements and 0.001924 relative L2.
Layer 1 expert output reached 0.017392 and layer 2 expert output
reached 0.230234. The latter is the first large change at these
capture boundaries. Layer 1 includes PLE ahead of attention, so the
trace does not distinguish PLE, hyperconnection mixing, projection,
or recurrent-state differences within that interval.
[Layer trace summary](../../benchmarks/results/20261204-qwen4-candidate/eager-mtp-decoder-layer-trace.json).

Layer 1's input, values before and after PLE, hyperconnection
attention input, and both GDN input projections matched exactly across
both ranks. The first remaining measured difference is at the GDN
output projection. The speculative process logged its decode-kernel
selector as cuda and bypassed the standalone gated-norm module taps,
consistent with the fused speculative path in the installed source.
The recurrent intermediate and fused normalization were not observed
at equivalent boundaries. This narrows the witness after PLE and input
projection without identifying the exact arithmetic or state transition.
[Layer 1 substage comparisons](../../benchmarks/results/20261204-qwen4-candidate/eager-mtp-layer1-substages.json).

Forcing the installed Triton GDN selector on both full-eager arms
left all 12 non-speculative outputs unchanged compared with automatic
dispatch. The MTP3 arm logged Triton selection and still matched nine
of 12 outputs. The same unconstrained JSON prompt diverged at token
25 on every repetition instead of token 81 under automatic dispatch.
The fused speculative path is therefore not necessary for the
observed end-to-end divergence. This test does not establish whether
the earlier Triton mismatch starts at the same decoder stage.
[Matched Triton selector control](../../benchmarks/results/20261204-qwen4-candidate/eager-triton-gdn-mtp-parity.json).

The corresponding Triton layer trace captured absolute position 47
in two different speculative rows. Slot one matched through layer 0
and diverged at layer 1 attention (0.001143 relative L2). Slot two
already differed at layer 0 attention (0.404571 relative L2). The
request reproduced the saved output in both modes, but the layer hook
did not record which row emitted the token or whether the other row
had the same accepted history. The large slot-two delta therefore
cannot be attributed to the emitted mismatch.
[Triton decoder trace summary](../../benchmarks/results/20261204-qwen4-candidate/triton-gdn-mtp-decoder-trace.json).

A repeat with sampler logging identified slot one as the emitted
row: the target ranked token 2614 first and the verifier emitted it.
Slot two was outside the accepted portion of an earlier verification
step with different proposed history. All 246 tensors at slot one
matched the earlier trace exactly across the two runs, including the
extra MTP draft-layer tensors. For the emitted token, layer 1 attention
is again the first measured divergence.
[Accepted-row correlation](../../benchmarks/results/20261204-qwen4-candidate/triton-gdn-mtp-accepted-row.json).

At the accepted Triton row, layer 1 again matched through PLE,
attention mixing, and both input projections. The first differing value
was the recurrent output entering gated normalization, with 100 and
86 different elements across the two ranks and relative L2 of 0.0004344
and 0.0002258. The gate input matched exactly. Sampler logging confirmed
the same accepted row and token 2614. This narrows the mismatch to the
convolution/recurrent computation or its entering state, before gated
normalization. Those internal inputs were not yet held fixed.
[Accepted Triton substage trace](../../benchmarks/results/20261204-qwen4-candidate/triton-gdn-mtp-layer1-substages.json).

With the Triton selector and packed recurrence disabled in both
full-eager arms, all 12 probes matched exactly. Relative to enabling
packed recurrence with the same selector, disabling packing changed
the non-speculative output at position 25 of the unconstrained JSON
prompt. The MTP3 output matched its earlier result and the unpacked
non-speculative output in all 12 cases. Both modes still reached the
96-token limit on that prompt. This implicates the packed reference
route for this witness and establishes a candidate configuration for
graph-mode and broader qualification.
[Unpacked Triton MTP comparison](../../benchmarks/results/20261204-qwen4-candidate/eager-triton-unpacked-gdn-mtp-parity.json).

The same unpacked Triton settings preserved all 12 exact-output
matches with the eager compiler backend and FULL_AND_PIECEWISE graphs.
In a matched BetterBench run, weighted decode rose from 45.1 to
85.4 TPS with MTP3. Aggregate output rose from 49.9 to 83.7 TPS at C1
and 129.9 to 170.0 at C4, with all requests successful. The unpacked
non-speculative reference is slower than the previous automatic
dispatch profile. The parity probes preceded BetterBench in both arms.
[Unpacked Triton graph benchmark](../../benchmarks/results/20261204-qwen4-candidate/graph-triton-unpacked-gdn-mtp.json).

The `qwen4-mtp-parity` gate retains the four greedy witnesses. On
each matched endpoint, run `python benchmarks/bin/check_qwen4_mtp_parity.py
capture --base-url "$BASE_URL" --model "$MODEL_NAME" --output "$ARM_JSONL"`
with the endpoint URL including `/v1`. Run the registered compare step
on the resulting no-speculation and MTP captures. All prompt IDs,
output IDs, visible text, and finish reasons must match across both
profiles. This focused gate complements the broader registered
correctness-equivalence gate.

For this candidate, set the following overrides in the standalone
Compose profile with three draft tokens. The compilation JSON sets its
own capture sizes. Use shared-memory RCCL and the io_uring Engram
configuration for the matched profile. Full release qualification is
tracked separately from this benchmark.

```dotenv
QWEN4_GDN_DECODE_KERNEL=triton
QWEN4_GDN_PACKED_RECURRENT_DECODE=0
QWEN4_COMPILATION_CONFIG='{"cudagraph_mode":"FULL_AND_PIECEWISE","backend":"eager","custom_ops":["all"],"cudagraph_capture_sizes":[1,2,4,8,16,32,64]}'
QWEN4_MTP_TOKENS=3
QWEN4_NCCL_P2P_DISABLE=1
```

Changing only the packed kernel's Q/K normalization from division by
sqrt to multiplication by rsqrt did not restore parity. The scratch
variant matched nine of 12 outputs against each baseline, and at
position 25 chose a third continuation on the unconstrained JSON prompt.
The two-line substitution is not adopted. The graph-enabled unpacked
Triton profile remains the candidate for broader qualification.
[Packed normalization control](../../benchmarks/results/20261204-qwen4-candidate/triton-packed-rsqrt-parity.json).

The unpacked candidate passed cold and restart smoke, three exact GDN
resumes with 4,352 cached tokens each, six structured JSON retrieval
cases, 12 long-context tool cases, 30 sampled tool attempts, 40
open-object and 40 client-shaped wire cases, and four XGrammar
isolation cases. In 1,237 seconds of mixed-context soak, 216 requests
completed without preemptions, container swap, or OOM events. Two
130,048-token requests ran concurrently, with median TTFT 40.6 s and
median decode 37.0 TPS per request after prefill. These measurements
use direct io_uring Engram and device FP8 KV.
[Live gates](../../benchmarks/results/20261204-qwen4-candidate/graph-triton-unpacked-live-gates.json) ·
[Mixed-context soak](../../benchmarks/results/20261204-qwen4-candidate/graph-triton-unpacked-mixed-soak.json).

Fresh matched boots of the unpacked Triton graph profile also passed
the permanent MTP witness gate (12/12 exact) and the registered
release equivalence verifier on all eight fixed-prompt requests.
[Matched release correctness](../../benchmarks/results/20261204-qwen4-candidate/graph-triton-unpacked-release-equivalence.json).


Fresh paired boots on the width-7-corrected image passed all 12 strict
MTP output-token, text and finish-reason witnesses and all eight fixed
release comparisons. The rendered service settings differ only by the
three-token MTP argument. Both arms restored the control endpoint.
[Final-image matched correctness](../../benchmarks/results/20261204-qwen4-candidate/final-image-release-equivalence.json).

The standard 8K BetterBench run used every category with ten passes
per category and 24 requests at each concurrency. Weighted median
decode was 71.1 TPS without speculation and 73.9 with MTP3. Aggregate
output rose from 70.2 to 78.4 TPS at C1, 85.5 to 126.2 at C2,
174.0 to 184.3 at C4, and 191.9 to 249.6 at C8. All concurrency
requests succeeded. This is the broader comparison for the 8K profile.
[Standard BetterBench](../../benchmarks/results/20261204-qwen4-candidate/graph-triton-unpacked-standard-betterbench.json).

On the unpacked Triton graph profile with MTP3 and device FP8 KV,
pinned RAM and direct io_uring Engram returned identical output IDs and
finish reasons for all 16 matched requests across 8K, 32K, and 128K.
Both ran two 130,048-token requests concurrently on each repetition.
At that length, median wave TTFT was 40.20–40.39 s with RAM and
40.71–41.08 s with io_uring. Sampled host memory stayed above 19.93 GiB
available for RAM and 40.14 GiB for io_uring. The RAM container reached
its 44 GiB limit and counted 42 memory-limit events during timed waves.
The disk container peaked at 14.01 GiB with zero limit events. Both
had zero container swap, OOM, and scheduler preemptions.

Direct io_uring is the production candidate's Engram configuration on
this 64 GB host. Keep RAM available as a functional fallback with its
measured memory cost. Keep concurrent host KV restore outside the
candidate profile pending exact live equivalence.
[Final-profile Engram placement comparison](../../benchmarks/results/20261204-qwen4-candidate/graph-triton-unpacked-engram-placement.json).


The width-7-corrected image also completed a bounded RAM fallback replay
with the settings below, host KV off, and the same FP8 KV, graph, and MTP3
configuration. All eight generated token sequences and finish reasons
matched the corresponding disk reference captures. This includes 8K C1,
32K C4 (three active), and 128K C2. The host retained 19.6 GiB of sampled
available memory at its lowest point. There were zero container swap,
OOM events or preemptions. Cgroup page reclaim remained observable. The
first cold run failed the strict no-limit-event check, and the diagnostic
retry observed 33 additional limit events in serving. The cgroup reported
about 25.3 GiB shared memory and 15.5 GiB of file memory excluding shared
memory at startup. The recorded fallback covers those bounded workloads.
Reserve direct io_uring for the sustained-load profile on ai-deploy.

```dotenv
QWEN4_ENGRAM_CONFIG='{"cpu_offload":true,"disk_offload":false}'
QWEN4_MEMORY_LIMIT=48g
```

[Cold RAM pressure](../../benchmarks/results/20261204-qwen4-candidate/final-image-ram-startup-pressure.json) ·
[Bounded RAM fallback](../../benchmarks/results/20261204-qwen4-candidate/final-image-ram-steady-state.json).

### Buffered Engram with a 12 GiB host KV pool

The buffered reader with a 12 GiB native host KV pool matched all
32 generated token IDs in the serialized 12,288-token prefix check.
The connector reported 10,880 restored prefix tokens and 236.67 MiB
loaded. It then completed 16 fresh-salt requests across 8K C8, 32K C4,
64K C2 and 128K C2. Both 130,048-token requests ran concurrently.
The longest TTFT in that wave was 51.81 seconds.

There were zero scheduler preemptions, cgroup OOM events, limit hits,
and final cgroup swap. Container memory peaked at 27.99 GiB, with
27.34 GiB reported available by the host at the final sample. Device
reads across the four waves totaled 22.27 MiB. The model file cache
was warm, so these reads do not establish buffered performance under
cache pressure. Fresh salts avoided prefix reuse in the capacity waves,
which therefore do not qualify concurrent host restore.
Receipt: `qwen4-buffered-hostkv12-WXyBBgY5`.

### Native KV planner and connector contract checks

Seven upstream planner cases passed on the assembled image with one
gfx1201 device exposed. They cover hybrid layout, draft-only buckets,
and target versus sliding-window draft allocation. The config-only
fixture used Qwen3-0.6B revision
`c1899de289a04d12100db370d81485cdf75e47ca`, SHA-256
`660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd`.
The earlier offline run lacked the fixture, and the explicit CPU
target required Triton CPU, which this ROCm image does not ship.
Receipt: `qwen4-native-kv-planner-offline-h0o0S56R`.

Three scheduler tests and five shared-region tests also passed in the
same image without GPU access. These cover duplicate in-flight load
delaying, exact per-group load boundaries, shared-prefix junctions,
and shared-memory registration fallback and unlink behavior.
The native scheduler test explicitly expects duplicate-tail load
delay. Porting the older Radiance recompute policy would therefore
require a new before/after test for correctness and queue latency.
These tests do not resolve the observed concurrent output drift.
Receipt: `qwen4-native-kv-cpu-V8oorJlP`.

### Matched buffered versus io_uring with 12 GiB host KV

Both readers completed the same 16-request capacity sweep on the same
image and host pool. All 16 responses matched by token IDs and finish
reason. Neither arm recorded preemptions, cgroup swap, OOM events, or
limit hits. Both separately passed the serialized host prefix restore.

| Input tokens × submitted concurrency | Buffered / direct median TTFT | Buffered / direct device reads |
| --- | ---: | ---: |
| 8,192 × 8 | 7.26 / 7.33 s | 8.65 / 518.00 MiB |
| 32,512 × 4 | 16.09 / 24.80 s | 13.23 / 1,002.39 MiB |
| 65,024 × 2 | 18.81 / 19.04 s | 0.30 / 982.77 MiB |
| 130,048 × 2 | 39.07 / 38.71 s | 0.09 / 1,926.11 MiB |

Buffered I/O benefited from a warm model file cache. Container memory
peaked at 27.99 GiB buffered and 27.78 GiB direct, with 2.94 versus
2.24 GiB non-shmem file memory at the final sample. The 32K difference
comes from one submitted wave per arm and needs repetition before
assigning a latency advantage. Device reads are host NVMe counters over
each request wave. These results pair the reader modes with a real host KV
allocation and demonstrate equivalent outputs for this workload, while
leaving concurrent host prefix restoration and sustained cache pressure
open. The reader selection remains explicit.
Receipt: `qwen4-direct-hostkv12-capacity-VSC02v1D/comparison.json`.


### Packaged explicit-reader contract

Image `sha256:5ae3faa3d6e8393e28ce965890c68f2f9309154c2e983bae341471830b3616dd`
combines the chat-history filter and explicit-reader guard. It retains
the source image's layers, entrypoint and command. A fresh container
verified actual pread under default seccomp and another verified actual
io_uring under the scoped profile. All 26 reader tests passed in each
container, including both explicit mismatch cases, and all nine
installed chat-history cases passed without a source mount.
On dual R9700s, this exact image started with TP2, FP8 KV, MTP3 and
active O_DIRECT io_uring. It passed both compactness settings for live
XGrammar, 30 of 30 sampled tool-schema cases, and 40 of 40 streaming
and non-streaming wire cases. The runner restarted the known-good parent.
Live receipt: `qwen4-packaged-reader-live-7MdmSTb8`.
Receipt: `qwen4-packaged-reader-contract-tNh51RLM`.


The installed-stack manifest records Python 3.14.10, HIP 7.16.26385,
vLLM `0.34.1rc1.dev0+g937ab3837.rocm101`, PyTorch `2.14.0+rocm10.1.0`,
Transformers 5.25.1, Triton `3.8.0+git669b31ac.rocm10.1.0`,
AITER 0.1.29.post1, and XGrammar 0.2.9. The installed Engram and
Transformers files match their prepared fixture hashes. The manifest
also captures the XGrammar manager hash, exact source and image parent,
added runtime layer, and the verified checkpoint revision. Receipt:
`qwen4-candidate-build-manifest-PsnjQiLa`.

### Packaged-image mixed-context soak

The history-overlay image `sha256:21744b38ed8d5a18346f971c9c80da6be02dd4be2e988d3a317b5ebe1f6eb405`
completed 330 requests across 45 waves in 1,205 seconds. It ran TP2,
native MTP3, direct io_uring Engram and FP8 KV with host KV disabled.
All requests returned 32 output tokens. The scheduler recorded zero
preemptions. The receipt validator found no container swap or OOM
events in any sampled wave.

| Input tokens × submitted concurrency | Completed | Peak active | Median / max TTFT |
| --- | ---: | ---: | ---: |
| 8,192 × 16 | 240 | 8 | 13.82 / 26.51 s |
| 32,512 × 4 | 60 | 3 | 16.27 / 26.17 s |
| 65,024 × 2 | 30 | 2 | 19.19 / 26.06 s |

Container peak memory was 16.38 GiB. Sampled host available memory
stayed at or above 37.91 GiB and sampled GPU hotspots peaked at 82 and
83 °C. This evidence belongs to the history-overlay image. The later
explicit-reader image has its own live gate. The runner restarted the
known-good parent after the soak.
Receipt: `qwen4-packaged-mixed-soak-ncUYAEHO/summary.json`.

### Tracked upstream snapshot

- [StillDeadcode Radiance 2.5.0](https://codeberg.org/StillDeadcode/radiance/src/commit/e96d7d3f0f510e583c915d0cf1e2752199064b24/docs/QWEN4-35B.md)
  adds a standalone Qwen4 path with GQA8, four-token QSA pages, BF16
  and INT8 KV kernels, and IQR/IQ8R recipes. The released data gives a
  kernel and quantization reference. Its documented cache and weight
  formats differ from this FP8-weight, FP8-KV TP2 qualification.
- [GGZ14's Codeberg overlay](https://codeberg.org/ggz14/radiance-vllm-mxfp4/commit/df0af7cf6bacaf9c305102d758d70a408b2cc4dd)
  still leads with its vLLM 0.32 R9700 port. The host embedding work and
  earlier lazy-GDN finding inform tests, while the current Qwen4 baseline
  uses the native Engram path.
- [AITER at 86f6e516](https://github.com/ROCm/aiter/tree/86f6e51617a400024be6a826c1aa2554138d85c0)
  has a gfx1201 unified-attention crossover gate (#9015) and a missing
  default GEMM config fix (#9014). Neither changes the native QSA path in
  the current profile. The Qwen4 MoE tuning rows (#9198) target gfx950 BF16.
  Retain the coherent pinned dependency stack while we isolate specific
  gfx1201 kernel bottlenecks.

Receipt: `qwen4-tracked-upstreams-mQMErYMT`.

Follow up on the exact StillDeadcode 2.5.0 source after the current
candidate comparison. Map its QSA, GDN and MoE changes to the measured
gfx1201 bottlenecks. Check FP8 weight and FP8 KV compatibility, TP2 behavior,
and the vLLM integration seam before selecting a port. Use matched numerical
and timing tests for changes that fit. Preserve a concrete compatibility or
performance finding for changes that do not fit this runtime.

### StillDeadcode 2.5.0 kernel review

Compared 2.4.1 `fe12b49a610b` with 2.5.0 `e96d7d3f0f51` for the
gfx1201 serving paths.

| Change | Applicability to the FP8 TP2 candidate |
| --- | --- |
| [GQA8 sparse QSA attention](https://codeberg.org/StillDeadcode/radiance/src/commit/e96d7d3f0f510e583c915d0cf1e2752199064b24/docs/QSA.md) | The kernel specializes on four-token KV pages and the standalone selected-page table. Use it as a reference if profiling isolates the native FP8 QSA scoring or decode kernel. A port needs a vLLM cache-layout adapter and an FP8 numerical oracle. |
| GDN recurrent fold | The changed guard decouples allocated convolution history from the query width of the current step. This matters for a deeper speculative band that still issues short queries. The candidate uses vLLM's native GDN backend and MTP3. The guard is relevant if a future fold integration handles wider draft bands. |
| FP8 weight layout and routed IQR/IQ8R | The FP8 layout entry now delegates to shared host packing code. The Qwen4 routed recipes require distinct quantized weight planes and were measured with their own serving setup. Keep the released Qwen FP8 checkpoint for this comparison. |

The release supplies useful implementation references. None of these
source changes is a drop-in patch for the measured FP8 TP2 profile.
Prioritize the matched integrated-versus-parent benchmark and trace
a reproduced regression before changing the active kernel path.

### Buffered and direct Engram under cgroup reclaim

The packaged reader-guard image ran both modes with a 12 GiB native
host KV pool, 32 GiB hard container limit, no container swap, and a
27 GiB reclaim threshold set after startup. Two passes each submitted
8K C8, 32K C4 and 128K C2. All 28 requests matched across modes by
token IDs and finish reason. Both modes restored the serialized
10,880-token host prefix exactly. The sampler observed zero preemptions
and no OOM or swap in either arm.

Buffered recorded 402 reclaim-threshold events and no hard-limit events.
Direct reached the 32 GiB cap during startup, recorded 3,271 hard-limit
events there, and added none during the measured waves. Its workload
added no reclaim-threshold events. Measured cgroup memory stall time
increased by about 1.4 ms for buffered and did not increase for direct
after the first sample. This is a bounded reclaim test with limited
steady-state stall, rather than sustained severe pressure.

The second 128K wave had median TTFT of 38.19 s buffered and 38.51 s
direct. Across all six waves measured NVMe reads were 23.30 MiB buffered
and 6.74 GiB direct. Buffered retained an effective warm cache for
these prompts despite reclaim. Direct retained less non-shmem file
memory at the final sample, 1.49 GiB compared with 1.94 GiB buffered.
Avoid treating the buffered arm's read traffic as a cold-cache result.
Receipt: `qwen4-engram-pressure-vtBLvAbM/summary.json`.

### Engram row-read and synchronization trace

A paired 8K C4 prefill probe on the reader-guard image instrumented
only Engram staging and row reads. Each profile recorded both TP
ranks. All four sampled completions matched by token IDs across
buffered and io_uring. The file cache was warm for the measured waves.

| Recorded per-rank scope | Buffered | io_uring |
| --- | ---: | ---: |
| Row reads, total | 54.14–54.38 ms | 150.05–150.11 ms |
| Row reads, median per call | 0.47 ms | 1.26–1.28 ms |
| Stream synchronization nested in staging | 5.91–5.92 s | 5.78–5.80 s |
| Full staging scope | 6.07–6.08 s | 6.14–6.16 s |

Device reads totaled 0.91 MiB buffered and 272.36 MiB direct. Slowest
TTFT was 6.23 s buffered and 6.33 s direct. Stream synchronization
waits for preceding GPU work, including dependencies needed to copy
token IDs to the host. The nested timings must not be added, and the
wait duration does not establish GPU idle time or recoverable latency.
Most recorded staging time was stream wait, so NVMe reads alone do
not explain the prefill duration of this warmed workload. Earlier
prefill overlap tests remain the evidence for declining that prototype.
Receipt: `qwen4-engram-lookup-profile-aML0kdLh/summary.json`.

### io_uring worker count and queue depth

A CPU-only probe read seeded 128-byte FP8 spans from the verified
checkpoint. It ran each reader setting in a fresh process on the
packaged image and compared every result byte for byte against the
buffered reference. Each configuration was measured twice in reversed
order, with five timed batches per batch size on each pass. The
separate RDNA4 build was active. Numbers below are ranges of the two
pass medians.

| Reader, workers / depth | 16 rows | 512 rows | 8,192 rows |
| --- | ---: | ---: | ---: |
| pread, 2 / 8 | 0.55–0.69 ms | 15.40–17.91 ms | 225.42–241.53 ms |
| io_uring, 2 / 2 | 0.29 ms | 7.38–7.70 ms | 109.68–115.67 ms |
| io_uring, 2 / 8 | 0.14 ms | 2.03–2.13 ms | 31.93–33.18 ms |
| io_uring, 4 / 8 | 0.14 ms | 1.28–1.30 ms | 18.49–18.55 ms |
| io_uring, 4 / 16 | 0.14–0.15 ms | 1.13–1.15 ms | 13.75–13.82 ms |
| io_uring, 16 / 16 | 0.14–0.15 ms | 1.24–1.25 ms | 14.50–14.60 ms |
| io_uring, 16 / 32 | 0.14–0.15 ms | 1.33–1.37 ms | 15.92–16.08 ms |

Four workers and depth 16 led the larger batches in this sample.
Depth 32 added no benefit at 16 workers. This is an I/O microbenchmark
with a two-CPU quota and synthetic checkpoint-row selection. Keep the
qualified serving measurements on the existing 16/16 configuration
until a matched serving check establishes the effect of 4/16.
Receipt: `qwen4-engram-queue-depth-Kd2LpSSx`.


### Strict tool schemas at long context

The packaged reader-guard image returned all exact nested values in
the four automatic package probes at roughly 64K and 123K prompt
tokens, in both streaming and non-streaming mode. The strict versions
returned four admission errors. XGrammar rejected the client's
floating-point export of the Int64 maximum. The exact integer
`9223372036854775807` compiled with the remaining schema unchanged.
Receipt: `qwen4-long-context-tool-replay-96u52QkU`.

The native Qwen3/Qwen4 tag path now reuses Radiance's existing bounded
Int64 compatibility helper. `RADIANCE_QWEN_INT64_BOUND_COMPAT=1`
normalizes only eligible copied strict tool schemas and leaves
the incoming request object intact. The standalone Compose example
forwards the setting and defaults to off. Clients can also send the
true integer maximum directly without the opt-in.
The packaged image
`sha256:8a56c4d3f23ec1fd677c02040524dc4ccc2b267a2ad6670ddc5a5e4070d6588a`
passed the installed XGrammar strict contract with alternating opt-in
and default-off requests. The same image with the explicit opt-in
passed all eight live replays. The four strict cases now completed at
64,516 and 122,877 measured prompt tokens and matched every nested
value and JSON type. Automatic cases continued to pass at 64,511
and 122,872 tokens. The existing client validator drives the
registered `qwen4-long-context-tool-live` gate.
Live receipt: `qwen4-long-context-int64-compat-dWluGyHW`.
Receipt: `qwen4-packaged-native-int64-2jhbVFcp`.

### Synchronous scheduler control for exact-token drift

The packaged history image repeated the non-speculative graph control
with asynchronous scheduling disabled. Four of eight paired request
outputs differed from their serial references, versus two of eight in
the asynchronous graph run. A fresh prefill of the same forced token
prefix disagreed with the decode transition in two of eight probes,
versus one of eight with asynchronous scheduling. The synchronous
serial repeat also differed for one prompt. Scheduler logs confirmed
two active requests during the paired comparison. This rules out
asynchronous scheduling as a necessary condition for the drift. The
probe does not identify the responsible layer or establish concurrent
host KV correctness. Keep the exact-token qualification gate intact.
Receipt: `qwen4-sync-scheduler-drift-lxpmCVJs`.

### Engram worker count in matched TP2 serving

The installed reader-contract image ran two waves per prompt size with
16 workers, then four workers, both at queue depth 16 and with active
O_DIRECT io_uring confirmed in the worker logs. Each wave submitted
four requests and generated 128 output tokens. All 16 matched request
pairs returned identical token IDs and finish reasons. The scheduler
admitted four active requests at 8,192 tokens and three at 32,512.

| Prompt tokens | Median TTFT, 16 workers | Median TTFT, 4 workers |
| --- | ---: | ---: |
| 8,192 | 4.126–4.155 s | 4.104–4.126 s |
| 32,512 | 16.183–16.225 s | 16.238–16.283 s |

The four-worker container reported 24 fewer tasks in each matched
Docker snapshot. CPU and memory snapshots were similar, and total
device bytes per wave differed by less than 0.2%. Four workers are a
viable lower-thread option for these shapes. Serving latency was
effectively unchanged at this sample size. Keep 16 workers in the
reference configuration used for the wider capacity and pressure
measurements. Receipt: `qwen4-engram-worker-serving-wDeKexY9`.

### Installed KV restore gate at the Qwen4 stack boundary

All 16 automatic release CPU gates passed on the source tree at
`a7a8e05` using the host Python without vLLM installed.
Receipt: `qwen4-release-cpu-ds4wooiD`.

The existing restore annotation check failed when explicitly run inside
the packaged Qwen4 image `sha256:8a56c4d3f23ec1fd677c02040524dc4ccc2b267a2ad6670ddc5a5e4070d6588a`.
The legacy fixture imports `FullAttentionSpec` and `KVCacheGroupSpec`
from `vllm.v1.kv_cache_interface`. The pinned planner now takes
`KVCacheLayerConfig` values and returns `KVCacheGroup` values. Draft
identity and manager policy must be verified on that new contract.
The source-only gate pass and earlier planner checks leave installed
restore equivalence open. Retain the legacy check for the existing
release stack.
Receipt: `qwen4-installed-kv-restore-iEMMy4It`.

The pinned stack's native cache manager passed all ten selected
GPU-free tests in the same exact image. These cover external block pool
accounting, loaded DFlash windows at aligned and unaligned token
counts, accounting for the first chunk after a connector load, and
tail coverage after rejected drafts. The registered
`qwen4-native-kv-restore-image` gate uses these upstream fixtures
against the installed runtime. These checks cover the allocation
policy. Concurrent Qwen4 MTP restore still requires exact live
trajectory evidence.
Receipt: `qwen4-native-kv-restore-pi3wFntj`.

### Packed recurrent GDN control

With synchronous scheduling and speculation disabled, setting
`VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=0` left exact-token drift
reproducible. Five of eight paired request outputs differed from
their serial references with the flag off, compared with four of
eight at its default. Fresh-prefill replay differed in one of eight
probes with the flag off and two of eight at default. Both settings
also had a serial repeat difference, and the two initial serial
responses differed across settings. Every paired wave reached two
active context and two active generation requests in the scheduler
logs. The run does not establish kernel-by-kernel dispatch or a
causal attribution from the count difference. It shows that disabling
this packed decode path is insufficient to qualify exact-token
consistency. Receipt: `qwen4-unpacked-gdn-drift-cWp4xHrk`.

### RAM versus disk with the observed host-KV budgets

With the same 44 GiB container limit, RAM-backed Engram served the
four capacity waves using an 8 GiB host-KV budget. Both disk modes
served the corresponding waves at 12 GiB. All 16 RAM outputs matched
the direct-disk tokens and finish reasons. All modes recorded 10,880
external prefix hits in their exact serial restore tests. The four
waves reached 8, 3, 2, and 2 active requests at 8K, 32K, 64K, and 128K.

| Engram / host KV | Peak cgroup memory | Host available after 128K wave | Median 128K TTFT |
| --- | ---: | ---: | ---: |
| RAM / 8 GiB | 44.00 GiB | 12.78 GiB | 37.64 s |
| Buffered disk / 12 GiB | 27.99 GiB | 27.34 GiB | 39.07 s |
| Direct io_uring / 12 GiB | 27.78 GiB | 27.72 GiB | 38.71 s |

None of these waves produced a preemption, cgroup swap, or OOM.
RAM reached the cgroup limit repeatedly, including at startup, with
15,955 cumulative maximum-limit events by the end. Neither disk run
hit the cgroup maximum in this comparison. At the tested limit,
direct disk therefore provided an observed 4 GiB larger host-KV
budget and about 15 GiB more host-available memory after the longest
wave, with roughly one second higher median TTFT. The disk budget is
a tested point, and the 12 GiB RAM attempt had previously failed to
start under the same cap.

For the 64 GB host, use direct io_uring for further production
qualification when preserving memory headroom is the priority.
Buffered disk remains useful when the page cache is warm. Keep
concurrent host KV outside the production profile until it passes
the exact restore gate. The matched capacity waves establish serving
capacity while configured for host KV. The serialized test establishes
that the connector actually restored an evicted prefix.
Receipts: `qwen4-ram-hostkv8-capacity-GgkPek5p`,
`qwen4-buffered-hostkv12-WXyBBgY5`, and
`qwen4-direct-hostkv12-capacity-VSC02v1D`.

### Combined runtime image CPU contracts

The exact assembled Int64 compatibility image
`sha256:8a56c4d3f23ec1fd677c02040524dc4ccc2b267a2ad6670ddc5a5e4070d6588a`
passed all nine installed Transformers history cases, installed
XGrammar request isolation, JSON escapes and termination, and native
strict Int64 isolation. Separate containers initialized the requested
pread and io_uring backends, and each passed all 26 reader cases from
the current tracked payload, including explicit backend mismatch
behavior. Only fixture files were mounted, and the io_uring arm used
the scoped seccomp profile. Receipt: `qwen4-exact-image-cpu-AW1FwqQI`.

### Prefill chunk boundary replay

The same two 5,129-token prompts ran with a 6,144-token budget and
a 4,096-token budget on the same synchronous, non-speculative TP2
image. In the first serial pass, iteration logs show each request
prefilled in one 5,129-token step at the larger budget and in
2,112-token and 3,017-token steps at the smaller budget.

| Prefill budget | Paired differences vs serial | Fresh prefill vs decode differences |
| --- | ---: | ---: |
| 6,144 | 4 / 8 | 1 / 8 |
| 4,096 | 8 / 8 | 4 / 8 |

The two initial serial trajectories both changed across budgets, and
serial repeat differences occurred at both budgets. Splitting prefill
correlates with more drift on these prompts, but a split is unnecessary
to reproduce it. Both paired arms reached two active generation
requests. This narrows the next numerical investigation to the
prefill/decode handoff and the batched decode step. It does not identify
the responsible operator or qualify concurrent host-KV restore.
Receipt: `qwen4-prefill-chunk-replay-vgk4OFBa`.

The assembled Int64 image's standalone Compose render matches the
tested inference arguments, model mount, PCI device mappings, IPC
environment, scoped seccomp contents and no-swap 44 GiB limit.
The Compose cache volume is separate from the benchmark bind mount,
and benchmark-only telemetry is excluded. The original exited
production container and image identity matched the private rollback
record. Verification was render-only.
Receipt: `qwen4-int64-deployment-render-0rYS9tP1`.

The rollback preflight also verified that the original image remains
available locally by exact ID, the preserved production container is
exited, and the production Compose files and environment match the
root-private archive byte for byte. The check reported file equality
and omitted secret values. A restart drill needs a separate authorized
production transition.
Receipt: `qwen4-rollback-preflight-HussGtSb`.

### Exact-image strict streaming repeat

The canonical long-context replay on the assembled Int64 candidate
passed seven of eight cases. The 64,516-token strict streaming case
finished with `tool_calls` but returned no tool-call delta. Its request
hash matches the earlier passing request, which emitted three
tool-call deltas. The failing response emitted reasoning and an empty
content delta. The paired non-streaming strict request and both
strict requests at 122,877 tokens passed. The same live run passed the
XGrammar compact/default checks. Its sustained-load stage did not run
because the exact tool gate exited nonzero. Preserve this failure in
qualification. The archived responses lack generated token IDs, so
they cannot distinguish missing generation from parser loss.
The registered replay now requests generated token IDs and retains them
in both response modes, so another failure can be examined against the
native tool delimiters. The wire checks for a valid tool call still apply.
Receipt: `qwen4-exact-image-live-zXw2WHZg`.

### Host KV retention on the tool recovery image

On both R9700s with direct io_uring Engram, FP8 KV and native MTP3, the
12 GiB and 20 GiB pools each restored the 12,288-token control prefix
before pressure. Both then handled nine identical distinct fill requests
and stored 14.56 GiB of KV data. The 12 GiB pool evicted the control prefix.
The 20 GiB pool retained 10,880 tokens and loaded 236.67 MiB on replay.
Both produced exact output token IDs with zero preemptions or container swap.

Minimum sampled host available memory was
26.0 GiB and 17.6 GiB
for 12 GiB and 20 GiB, respectively. The 20 GiB run reached the 44 GiB
container limit with reclaimable file-backed pages present and zero OOM
events. This supports larger reusable prefix residency with disk-backed
Engram. Concurrent restore equivalence and sustained host KV behavior remain
separate qualification requirements.

Replay the comparison as `qwen4-host-kv-retention-live` with a dedicated
loopback development endpoint whose local prefix cache can be reset.
Use `QWEN4_HOST_KV_EXPECT=evicted` for the 12 GiB arm and `retained` for
the 20 GiB arm. Set `QWEN4_CGROUP` to that container's cgroup v2 path.
Run each arm on a fresh server with the same image, FP8 KV, MTP3 and
io_uring Engram. The gate requires exact output IDs in both arms.

Receipt: [host KV retention](../../benchmarks/results/20261204-qwen4-candidate/host-kv-retention.json).

### Visible tool calls and stream finish reasons

A CPU reproduction against the pinned, unmodified serving code produced
`tool_calls` with no visible tool delta. When parallel tool calls are
disabled and the parser supplies only index 1, the shared stream processor
used to mark a call as streamed before filtering that delta out. The
qualification image now counts calls after filtering. In the packaged
image, six cases passed, including suppression, normal tool streaming,
truncation, and forced named-tool finishes.

Image: `sha256:1478f86e2444ed472568b3d18b763bfa29fae85a9e38e237c0fb433b39fe6db0`.
Receipt: `qwen4-packaged-stream-finish-DclGNPKj`. The archived long-context trace lacks generated IDs
and pre-filter parser indices. The fix makes the finish reason reflect the
visible stream, while the separate live exact-tool gate must still recover
the correct tool and arguments.

### Recovering a valid call after an empty envelope

With the native parser and captured output IDs, inserting empty tool
markers ahead of a previously successful call reproduced the missing
delta. The empty envelope consumed parser index 0 and the valid call
started at index 1. Single-tool streaming now selects the first emitted
call, maps that call's fragments to wire index 0, and keeps filtering
later calls. Parallel-enabled streams preserve the parser indices.

The exact packaged image `sha256:0661f87514e87359fc75dec30fb4d12b01c359e1b64b16e2c6ccb6198c12b582`
passed seven CPU stream regressions. Six native-parser token replays
also passed with the same recovery logic and exact argument validation.
The original live failure is still unattributed. The 64K and 120K live
gate remains required. Receipt: `qwen4-packaged-empty-tool-recovery-x2ZMSlN7`.

The live control and recovery images each passed 12 byte-matched requests
across roughly 64K and 120K contexts. All 16 streaming responses across the
two arms included generated IDs, both native tool delimiters, and a visible
index-0 call. The original intermittent failure did not recur in either arm.
The injected empty-envelope replay remains the controlled discriminator
between the two implementations.
Receipt: [matched live control](../../benchmarks/results/20261204-qwen4-candidate/stream-recovery-matched-control.json).

### Isolated GDN prefill at the live split

On one R9700, the assembled image's native Triton GDN prefill was
bit-exact for two synthetic inputs with the Qwen4 TP2 per-rank head
geometry, BF16 activations and FP32 recurrent state. Both the full
5,129-token run and the 2,112 + 3,017-token run produced the same
outputs and final state, including all 6,178,816 suffix elements per
seed. The standalone `qwen4-gdn-chunk-resume` check captures this
contract. The fixture bypasses projections, convolution, QSA, model
activations and collectives. It isolates the recurrence and leaves
the end-to-end drift unresolved.
Receipt: `qwen4-gdn-chunk-oracle-N4IEUcCl`.

### Strict streaming token traces

Seven follow-up streams and one non-streaming control emitted one
complete native Qwen4 tool call on the exact assembled image. Both
the active-reasoning and `reasoning_effort=none` requests worked in
this sample. Raw token IDs decode to the native tool-open and
tool-close markers in every complete capture, and the shared client
validator accepted the nested values in the first seven captures.
The earlier `off` API request was rejected at admission; the native
renderer maps the valid API value `none` to its internal off mode.
The successful repetitions do not explain the original missing call,
whose stream lacked raw token IDs. The canonical gate now runs
three byte-identical strict streaming attempts per context.
Receipts: `qwen4-strict-stream-token-trace-WPnWvMIF`,
`qwen4-strict-stream-followup-zArHEMG5`.

The shared parser-engine structural tag gate and speculative XGrammar
termination and reasoning-boundary gate also passed in the exact
assembled candidate. The parser gate used the pinned Qwen4 checkpoint
tokenizer while exercising the shared Qwen parser delegation. Both
checks are in the Qwen4 qualification plan. These are installed CPU
contracts, and the missing-tool live failure remains open.
Receipt: `qwen4-shared-parser-image-9VZpt6If`.

### Exact-image sustained load

The assembled Int64 candidate completed ten mixed-context cycles in
1,314 seconds across both R9700s. The workload returned all 240
requests and 7,680 output tokens. It recorded zero preemptions,
container swap, or OOM events. Cgroup peak memory was 14.18 GiB,
minimum sampled host available memory was 39.92 GiB, and sampled
GPU hotspots peaked at 82 °C and 83 °C.

| Prompt tokens | Submitted / peak active | Median / p95 TTFT | MTP verified-token acceptance |
| --- | ---: | ---: | ---: |
| 8,192 | 16 / 8 | 13.76 / 26.16 s | 68.2% |
| 32,512 | 4 / 3 | 16.17 / 25.95 s | 61.4% |
| 65,024 | 2 / 2 | 18.91 / 25.61 s | 67.3% |
| 130,048 | 2 / 2 | 38.52 / 51.49 s | 62.3% |

The run used 2.5 GiB of device FP8 KV per rank and direct io_uring
Engram. It establishes sustained operation at the measured shapes.
The canonical strict streaming failure and exact concurrent host-KV
restore are separate open gates.
Receipt: `qwen4-strict-stream-followup-zArHEMG5`.

The installed serving parser, selected through `ParserManager`, replayed
four successful captured token trajectories through the actual chat stream
processor. All 32 combinations preserved the exact typed call, using the
observed partitions and fixed widths of 1, 2, 3, 4, 8, 16, and 64 tokens.
This rules out those re-partitions of the available trajectories as a
reproducer. The original failed trajectory still needs a raw-token capture.
Receipt: `qwen4-strict-parser-partitions-JqH2W5uG/serving-parser.jsonl`.

### Matched device FP8 KV budget comparison

Raising the per-rank device KV budget from 2.5 GiB to 4 GiB raised
the planner estimate from 295,674 to 473,992 tokens, with the same
image, 6,144-token prefill budget, direct io_uring and MTP3.
At 8K, submitted concurrency 16 reached nine active requests
instead of eight. The 32K, 64K, and 128K shapes reached the same
three, two, and two active requests respectively. Median TTFT stayed
within half a second at every shape. All 31 outputs preserved the
exact token IDs and finish reasons, with zero preemptions.

The minimum sampled free VRAM fell from 5,922 to 4,384 MB per
GPU. Keep 2.5 GiB as the example default. More KV allocation alone
did not increase active long-context concurrency in these waves.
Receipt: `qwen4-device-kv4-capacity-ZOR7V0b6`.

### Upstream batch-invariance control

The matched TP2 control with `VLLM_BATCH_INVARIANT=1` failed before
inference. Both workers rejected the selected `GDN_ATTN` backend
through vLLM's batch-invariance capability check. No requests were
scored in this arm. The existing experimental endpoint restarted
during cleanup. Retain the capability check. A forced config
override would bypass the upstream guard without establishing
numerical invariance.
Receipt: `qwen4-batch-invariant-control-h2NLSmFp`.

The five captured fresh-prefill versus decode disagreements also
change top-logprob order. The observed top-one margins span 0.125–1.0
nats in decode and 0.375–4.5 nats in fresh prefill. In every case each
winner remains in the other path's top five. These captures show
ranking changes even when one path separates its winner by several
nats. The result is stronger than a tie-breaking explanation and
still does not identify which operator changed the ranking.
Receipt: `qwen4-prefill-chunk-replay-vgk4OFBa/fresh-prefill-logprob-comparison.json`.

### Matched prefill budget comparison

The exact candidate ran the same 8K/C4, 32K/C4, and 64K/C2 waves
with 6,144 and 8,192 maximum batched tokens, holding the FP8 device
KV budget fixed at 2.5 GiB per rank. All ten paired outputs matched
exact token IDs and finish reasons. Both runs had zero preemptions.

| Prompt / submitted concurrency | Median TTFT at 6,144 | Median TTFT at 8,192 | Peak active at 6,144 / 8,192 |
| --- | ---: | ---: | ---: |
| 8K / 4 | 4.14 s | 4.58 s | 4 / 4 |
| 32K / 4 | 16.06 s | 15.71 s | 3 / 4 |
| 64K / 2 | 19.05 s | 19.03 s | 2 / 2 |

The larger budget admitted one additional active 32K request in the
sample, with mixed effects on latency. Keep the tested 6,144
reference pending a repeatable benefit on the workload mix.
Receipt: `qwen4-prefill-budget-ab-Ewy2z4H6`.

### Eager TP2 layer transition trace

The exact candidate source was instrumented with a temporary
read-only model source mount. Each worker recorded a 5,132-token
transition at the same token position through autoregressive decode,
fresh prefill and a repeat fresh prefill. The control used isolated
single requests, zero prefix hits, eager execution and no speculation.
The paths selected tokens 15666, 20178 and 15666 respectively.

Both ranks had bit-identical layer 0 inputs. The earliest observed
decode/prefill difference was the layer 0 linear attention output
(relative L2 0.00434 on both ranks, 1,199 differing elements). The
two fresh prefill runs matched through layer 2. The earliest
observed repeat difference was layer 3 full attention output
(relative L2 0.000758, 47 differing elements on both ranks).
These points isolate two different comparisons. The layer 0 trace
still includes its input mixing, convolution, recurrent attention
and output projections. The layer 3 finding likewise does not
identify an individual QSA kernel. The diagnostic image mount was
temporary, and these results do not change the qualification profile.
Receipt: `qwen4-layer-transition-trace-c8qKq9e0`.

With attention substages traced, both ranks again had identical
layer 0 input rows. The first decode/prefill difference appeared
before the GDN projections, after layer 0's hyperconnection input
mix. One element moved by 0.000122. Relative L2 difference then
grew to 0.00199 and 0.00468 on the two ranks at the GDN recurrence
output, before gated normalization. The two fresh-prefill runs
remained identical through all traced layer 0 substages.

For the fresh-prefill repeat at layer 3, the projected QKV rows
were identical. The right rank first differed at the gated
attention result before output projection, while the left rank
matched there. After output projection the difference appeared on
both ranks. The two fresh-prefill runs still selected the same
next token in this arm. These results isolate the first observed
divergences to the layer 0 input mix and an internal layer 3
attention stage, and do not identify individual arithmetic
operations or a correctness fix.
Receipt: `qwen4-attention-substage-trace-IKr02wlE`.

The standalone hyperconnection probe used the traced layer 0 input
row and the exact checkpoint weights on one R9700. With the native
ROCm unquantized GEMM dispatcher, normalization, down projection and
SiLU were bit-exact between batch sizes 1 and 5,132. The up projection
changed one element by 0.015625, and the mixed output changed one
element by 0.00012207, the same magnitude measured at this boundary
in the TP2 trace. The native route matched exactly at batch sizes
2, 4, 8, and 64. Plain PyTorch linear moved the single-element
difference to batch size 64. These results reproduce the
batch-shape sensitivity at the shared up projection and leave
end-to-end numerical qualification open.
Receipt: `qwen4-hc-row-micro-Mh2YMA8h`.

The upstream batch-invariant linear kernel, called only for the
isolated captured up projection, was bit-exact across 1, 2, 4, 8,
64 and 5,132 rows. It consistently rounded one element differently
from the FP64 CPU reference rounded to BF16. Native ROCm matched
that reference at one row and changed one element at 5,132.
The large warm microbenchmark averaged 629 µs with invariant
linear versus 446 µs with native dispatch. This identifies a
candidate for a scoped numerical control. It does not establish an
end-to-end fix or justify changing the production route.
Receipt: `qwen4-hc-up-invariance-tcc7CoGw`.

In a full-model eager control, a temporary hook substituted invariant
linear for layer 0's hyperconnection up projection only. The layer 0
mixed input then matched bit for bit on both ranks for decode versus
fresh prefill. The first remaining difference moved to the GDN QKVZ
projection, with four and two differing elements on the two ranks.
The recurrence outputs still differed. Decode and both fresh-prefill
runs selected token 198 in this sample, on the prefix produced by the
instrumented candidate. This was a scoped causal check, not proof of
restored batch invariance. The hook is not part of the packaged image.
Receipt: `qwen4-layer0-invariant-projection-IcUo5vrx`.

Using the captured bit-identical mixed input and the checkpoint's
actual BF16 QKVZ weights split into the two TP shards, the isolated
projection reproduced the full-model batch drift. Native ROCm
changed four and two elements in the rank shards at 5,132 rows,
with maxima 0.0078125 and 0.00390625, matching the live trace.
The invariant projection was consistent across the tested batch
sizes on both shards. At 5,132 rows it averaged about 1.83–2.03 ms
versus 0.95–1.20 ms for native dispatch in the short microbenchmark.
It also rounded some elements differently from the FP64 CPU result
rounded to BF16. This isolates a second matrix dispatch difference
and does not establish a tolerable whole-model performance trade-off.
Receipt: `qwen4-gdn-qkvz-row-t3hiMnfC`.

Holding both the layer 0 hyperconnection up and GDN QKVZ projections
invariant removed the measured differences before the native GDN
core at the traced position. The recurrence output still differed
on both ranks (relative L2 0.00255 and 0.00457), and greedy decode
selected 15666 while both fresh-prefill attempts selected 20178.
The decode trace generated the same four IDs as the native
attention-substage control. The result leaves convolution, prior
recurrent state, and the recurrence arithmetic to discriminate.
The two projection substitutions alone are insufficient for exact
end-to-end replay and are absent from the packaged image.
Receipt: `qwen4-layer0-invariant-qkvz-i4Ia1bqy`.

A same-state isolated GDN test compared native packed recurrent
decode with native prefill preparation plus chunked recurrence for
one token. It supplied the same traced projection row as a stand-in
for post-convolution input, the actual checkpoint decay parameters,
and identical zero or seeded FP32 starting states. Packed decode
used a valid state slot above the reserved null slot. Across both
rank shapes, output relative L2 differed by 0.0040–0.0126 and
final-state relative L2 by 0.00233–0.00267. The arithmetic paths
can therefore diverge on equal inputs without a convolution or
prior-state difference. This fixture does not measure the full
model's convolution and uses the captured row outside its original
history.
Receipt: `qwen4-gdn-step-valid-slot-2GRGKB3E`.

Using the prefill path's exact BF16-normalized Q and K in the
packed decode kernel reduced the difference in all four isolated
cases. Output relative L2 fell from 0.0040–0.0126 to
0.00271–0.00354. Final-state relative L2 fell from
0.00233–0.00267 to 0.00160–0.00218. Q/K rounding is one
contributor. The remaining error calls for a comparison of gate
arithmetic and reduction or intermediate precision rather than a
serving-wide normalization change.
Receipt: `qwen4-gdn-normalization-ab-PRc6KknZ`.

With identical prepared Q, K, V and gate tensors, generic recurrent
decode exactly matched the BF16-rounded FP64 recurrence output in
all four one-token cases. Its state relative L2 error was below
(5.1 \times 10^{-8}). Chunked prefill still differed from that same
reference by 0.00271–0.00354 in output and 0.00160–0.00218 in state.
These are the residual errors seen after matching normalization.
The test isolates the remaining difference to chunk recurrence
arithmetic or intermediate precision for this fixture, independent
of different gate inputs. The reference covers one token and does
not qualify a replacement for the long-context prefill kernel.
Receipt: `qwen4-gdn-identical-gates-BA59qGgd`.

For the one-token case, a CPU reconstruction of the chunk kernel's
explicit BF16 intermediate casts reproduced the GPU final state.
The zero-state cases matched exactly and the nonzero-state cases
matched within 1e-8 relative L2. Omitting only the residual-value
cast left roughly 0.00117–0.00120 relative L2 in the nonzero-state
cases. The staged computation rounds the beta-weighted values and
keys, casts the incoming state for the prediction dot product, and
rounds the update before multiplying by the key. This explains the
measured state difference for this fixture. It leaves the multi-token
triangular solve and the cost of a precision change to qualify.
Receipt: `qwen4-gdn-wy-rounding-2LIfEpNy`.

The matched-gate FP64 comparison now covers 1, 63, 64, 65, and 129
tokens using seeded variations of the captured projection rows and
the checkpoint decay parameters. Both rank shapes show the residual
difference on either side of the 64-token chunk boundary. Across ten
cases, chunked prefill output relative L2 error was 0.00324–0.00433
and final-state relative L2 error was 0.00217–0.00356. The generic
recurrent path stayed below 2.3e-5 for output and 8.8e-7 for final
state. This provides a multi-token numerical reference for evaluating
precision changes. It does not measure real-request throughput or
qualify recurrent prefill as a replacement.
Receipt: `qwen4-gdn-multitoken-reference-jBfO05iL`.

A one-R9700 microbenchmark timed chunk prefill and generic recurrent
prefill with identical prepared tensors. The recurrent path used
one in-place state slot and matched the output and final state of
the path retaining every token's state. Five warmed iterations
averaged 0.22 vs 0.10 ms at 64 tokens, 0.18 vs 0.77 ms at 512,
and 0.35 vs 3.27 ms at 2,048 (chunk vs recurrent). This excludes
projections and convolution and includes the recurrent fixture's
state reset. It argues against substituting sequential recurrence
for long chunks. A short-tail dispatch still needs an end-to-end
numerical and timing control before it can change a serving profile.
Receipt: `qwen4-gdn-precision-cost-Sd4MssyA`.

### Independent GDN recurrence regression

The installed-image oracle compares both native Triton recurrence paths with
an FP64 CPU implementation at the Qwen4 TP2 rank shape. Two seeded fixtures
cover 1, 63, 64, 65, and 129 tokens with nonzero initial state. All ten cases
passed on one R9700. Maximum relative L2 was 2.16e-05 for generic recurrent
output and 2.47e-07 for its final state. The respective chunked-path
maxima were 0.00411 and 0.00305. These are synthetic kernel
results. Live cached-prefix equivalence and request-shape stability remain
separate gates.

Receipt: [GDN recurrence reference](../../benchmarks/results/20261204-qwen4-candidate/gdn-recurrence-reference.json).

### GDN WY input-rounding compensation

An isolated gfx1201 A/B split the scaled WY inputs into a BF16 value
and BF16 residual, accumulating both matrix products into FP32. Both
arms used the same pinned image and recurrent reference. The variant
improved chunked output and state error in eight of ten seeded cases.
Maximum output relative L2 fell from 0.00411 to 0.00377 and state
error fell from 0.00305 to 0.00258. CUDA graph replay cost rose
6.3%, 7.6%, and 7.6% at 64, 512, and 2,048 tokens, respectively.

The isolated change leaves substantial residual error and does not
qualify end-to-end invariance. Keep the shipped kernel and use this
result to bound the contribution of WY input rounding.
Receipt: [matched WY compensation](../../benchmarks/results/20261204-qwen4-candidate/gdn-wy-compensation.json).

### Legacy MTP early termination

The Qwen3.8 FP8 TP2 eager smoke matched all six cases with the default
ported policy, but the bounded activation trace sampled only width 3.
A subsequent forced-short arm verified 32 width-one observations
across the two ranks. Five cases matched the preserved fixed-width
control, including all named-tool arguments. One concurrent C# unit-test
completion diverged at token offset 30 (zero-based).

The forced cap fails the exact-output gate. Preserve the negative result
and keep the port outside the packaged Qwen4 runtime. The comparison needs
repeated same-width scheduling controls before attributing the mismatch to
the policy. Receipt: [short-draft TP2 test](../../benchmarks/results/20261204-qwen4-candidate/legacy-mtp-port-short-draft.json).

### Structured output on raw completions

The Compose restart candidate retrieved the correct code in all four
long-context cases. At 65,024 input tokens, the raw plain response added
punctuation and failed its first-line format check. At 130,048 input tokens,
the raw JSON response returned the correct object, followed it with unrelated
text, and exhausted the generation budget. The strict JSON gate failed.
The native tokenizer and XGrammar replay rejected the first archived token.
The Qwen4 reasoning adapter found no reasoning end in those output tokens.

The raw completion frontend returns generated text in one channel. Its
structured requests now set the engine reasoning state to ended when
generation begins, so JSON constraints apply from the first token. The
change is scoped to structured raw completions. The image gate
`raw-completion-structured-reasoning-image` passed on the isolated derivative
and failed on its unmodified parent. The same gate passed on normally
packaged image `sha256:d1cc95b0c69870e5e5bc74fd9c5f35c8ffe5a2eda608f6f9d788fee987061155`.
The build inputs and inspected module hashes are recorded in
`benchmarks/results/20261204-qwen4-candidate/raw-grammar-image.json`.
The packaged TP2 MTP3 image passed raw JSON at 8,192, 32,512, 65,024,
and 130,048 tokens and passed streaming at 8,192 and 130,048 tokens.
Every input token hash matched the original run. Both 130,048-token
responses returned the same 14 output token IDs and stopped normally.
The original failing receipt and the corrected cases are preserved in
`benchmarks/results/20261204-qwen4-candidate/raw-grammar-live.json`.

### Compose restart and sustained direct Engram serving

Image `sha256:0661f87514e87359fc75dec30fb4d12b01c359e1b64b16e2c6ccb6198c12b582`
passed cold-start inference, restart inference, and three exact live GDN
prefix-resume cases. After restart each rank held 11 direct-I/O checkpoint
descriptors and consumed more than two million io_uring completions in a
soak sample. The device-only FP8 KV profile completed 240 requests across
40 workload waves in 1,330 seconds. Peak container memory was 15.34 GiB,
minimum sampled host-available memory was 39.85 GiB, and peak GPU hotspots
were 82 and 83 °C. There were no preemptions, container swap, or OOM events.

| Prompt tokens | Submitted / peak active | Median TTFT | Median end-to-end output TPS |
| --- | ---: | ---: | ---: |
| 8,192 | 16 / 8 | 14.72 s | 19.03 |
| 32,512 | 4 / 3 | 16.53 s | 4.84 |
| 65,024 | 2 / 2 | 19.12 s | 2.44 |
| 130,048 | 2 / 2 | 38.83 s | 1.22 |

The workload generated 32 tokens per request. Median 128K per-request decode
throughput after the first token was 36.8 TPS. The independent raw JSON
gate failed before the soak and remains a separate release gate for the
image containing the fix. Concurrent host KV was outside this run.
Receipt: `qwen4-compose-restart-4Wrun8k1`.

### Scoped skinny GEMM kernel comparison

On one gfx1201 worker, both the legacy kernel and the native upstream
dispatch exactly matched the rounded BF16 FP64 reference and their own
Torch reference on 25 deterministic fixtures. Relative to each image's
Torch path, median speedup was 1.88× for legacy and 1.00× for upstream.
The legacy route slowed the 1,280 × 5,120 weight with 64 activation rows
to 0.60× Torch throughput. Its 256 × 2,048 weight cases gained 1.28× to
1.50×. Four of the five measured weights have a 5,120 input dimension,
whereas the selected Qwen4 checkpoint has a 2,048 hidden dimension.
The measurements support investigating a shape-scoped port with a Qwen4
dispatch trace and matched serving results. They do not establish an
end-to-end Qwen4 gain. Receipt: `qwen4-skinny-gemm-gpu-iukODKun`.

### Composite top-k/top-p boundary ties

On one gfx1201, the experimental composite sampler matched the native
reference on all 24 seeded cases. Graph timings include each input copy.
At Qwen4 vocabulary size 248,320, median native-to-composite latency ratio
was 4.63×. Both 96-way boundary-tie fixtures disagreed with the reference on
120 mask positions each. The fixed candidate window omits tie probability
mass outside that window. It can also order equal values differently from
the full sampler. Preserve native sampling. A future guarded route needs
an exact fallback before mutating logits, with both a graph-safe dispatch
path and measured benefit after accounting for the guard. Receipt:
`qwen4-topk-dispatch-gpu-WxYe7YNC`.

### Matched concurrent host KV restoration

The packaged recovery image compared two concurrent requests with local
device-prefix hits against two requests restored from a 12 GiB host KV
pool. The arms used distinct salts per request and alternated order.
All four pairs reached two active requests. Each request reused 10,880
tokens in both arms. Each host arm recorded 21,760 external hit tokens
and 496,336,896 transferred bytes. Device arms recorded no host transfers.

Five of eight outputs matched exactly. The mismatches started at
generated token positions 0, 0, and 3. The first differed only in its
leading newline token, with the same remaining token IDs. This shows
concurrent transfers and fails exact output equivalence. Keep concurrent
host KV outside the qualified profile. The receipt does not isolate a
cache-copy fault from integration effects on scheduler timing or
numerical execution. Receipt: `qwen4-hostkv-device-resume-control-yHoEuUoJ`.

### Merged RDNA4 !56 regression on ai-deploy

The normal legacy image at merged revision
`6c8a03b30ed62dac3b6d98238198954a4c90ed72` passed three exact GDN
prefix-resume cases with 3,200 cached tokens, 30 sampled tool-schema cases,
and 40 open-object wire cases. The Qwen3.8 checkpoint needed explicit
Quark weight quantization. The run kept FP8 KV and both tool compatibility
switches. This result applies to the legacy image. The native Quark
one-token comparison still had one cross-backend difference and one
grouped repeat difference. Keep the native route opt-in.
[Legacy image and gate receipts](../../benchmarks/results/20261204-qwen4-candidate/legacy-rdna4-tp2.json).

An eager TP2 replay reproduced the saved token flip (7189 serial, 1597
grouped) at the same last prompt position. The final chunk contained 4,033
aggregate rows serially and 4,096 when grouped. The layer-0 routed-expert
reference passed on both ranks in both runs and after the isolated routed
reduction. Reduced error was below 0.33% against a 1.5% relative-L2 limit.
The two runs selected identical experts but supplied different hidden states,
logits, and routing weights. The next comparison holds the target sequence's
GDN chunk boundaries and initial state fixed while varying independent
peers, then varies the chunk partition with no peers. These results apply
to the diagnostic legacy image.
[Live capture and reference](../../benchmarks/results/20261204-qwen4-candidate/legacy-quark-layer0-reference.json).

### Concurrent host KV without speculation

The matched host KV replay repeated the four concurrent device-versus-host
comparisons with MTP disabled. Both requests reused 10,560 tokens in all
arms. Each host wave measured 21,120 external hit tokens and 437,944,320
transferred bytes, with two active requests. Three of eight outputs
matched exactly. Across four repetitions, the device arm generated three
distinct token sequences per request and the host arm generated two. The
drift occurs without speculative decoding and exists within the device-only
arm. This leaves scheduling and numerical reproducibility unresolved along
with host restoration. The device-side cache block footprint differs from
MTP3, so the match counts are diagnostic observations from separate boots.
The container peaked at 28.14 GiB with zero swap and OOM events.
The registered concurrent exactness requirement remains in force.

The packaged Qwen4 candidate passed eight byte-exact `swap_blocks_batch` round
trips across both physical GPUs. Each trial copied eight spans between pinned
host memory and device memory, using separate streams with event ordering,
and verified the destination and the 64-byte gaps. This qualifies the tested
copy primitive. Serving cache block mapping, scheduling, and concurrent output
equivalence still require their own evidence.

The rebuilt r4d skinny GEMM preserved all ordered top-eight experts in 18
graph-replay cases using the official checkpoint's router weights from layers
0, 20, and 39 and seeded BF16 inputs. Native and r4d logits matched exactly
in 6/18 cases. Maximum relative L2 against the rounded FP64 reference was
0.00005644 for native and 0.00000625 for r4d. The isolated kernel was roughly
1.20–2.28× faster in 17/18 cases. The remaining M=9 case was effectively
tied. Dispatch remains unchanged pending measured serving impact and
representative model-activation coverage.
