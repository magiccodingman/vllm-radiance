# vLLM 0.35 upgrade and R9700 performance roadmap

Campaign journal. Hardware availability and planned stages below describe earlier checkpoints. Confirm fresh allocation and consult the [profile registry](../../performance/registry.yaml) and [transfer matrix](../performance/TRANSFER_MATRIX.md) for follow-up work.

Workstation development branch `codex/radiance-upgrade-performance` starts at
`eb98eb0f02221d053b969c428f8540f0c086746e`. Keep the deployed image, launch
profiles and evidence intact. Roll back by selecting the original image digest
with its corresponding profile. No default promotion from source tests.
Leave AI Deploy Builder's !110 → !111 → !112 stack alone. Reconcile an exact
reviewed tip in a disposable integration worktree after independent work.

## Migration first

[Release](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)
4cc0dd4cb95e7cbe783e2532778520cfda95b914 replaces 0.34.0
62d4bc3c7e33b1b6c906e233e6af2d3506c482ca in the source candidate.
First isolate source changes against ROCm 10.0, Torch 2.13, Triton 3.8,
torchvision 0.28 and AITER 0.1.26. Compare the coordinated ROCm 10.1,
matching Torch build, AITER 0.1.30.post2 and MORI 1.2.4 stack separately.
Check XGrammar 0.2.9, Transformers 5.18, Quark and compiler requirements.
Audit removed mamba-cache-mode, log-config-file and lm-format-enforcer,
hybrid cache planning (#66938), graph sizes and anchor-first DFlash2 (#68827).
Preserve structured output, request isolation, parsers, GDN state, prefix
resume, FP8 KV and offload gates. Test affected behavior once per change.

The release registry has Qwen4Exp only for this family. Preserve the separate
[Qwen4 base](https://github.com/vllm-project/vllm/pull/71659) and exact
[Engram imports](../../upstream/vllm-qwen4-engram/SOURCE_PROVENANCE.json)
(#69479 and #66464). Require real model registration, processor, QSA/GDN,
reasoning and tool paths before switching that image. Never alias Exp to MoE.

## GPU priorities — IQR first

This order supersedes the older backlog and PR #52 sequence below.
Stage 2 uses workstation GPU 1 only. Leave ai-deploy untouched.
Make IQR the main performance track and **Qwen4 IQ5R-V4** the primary
benchmark and prospective production candidate. Keep MXFP4 supported
with #52 as a control, retain official FP8 and preserve release gates
and production defaults.

[StillDeadcode’s Qwen4 evaluation](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iqr-v4/blob/55a158458c48806f745b01dc5112ec418991bf88/README.md)
reports these results against BF16. For measured TP1 results see the Stage 2 handoff below.

| Format | File GiB | Estimated VRAM GiB | Mean KL | p99 KL | Top-1 agreement | PPL change |
|---|---:|---:|---:|---:|---:|---:|
| IQ5R-V4 | 44.26 | 25.2 | 0.01498 | 0.1929 | 95.94% | +0.008% |
| IQ4R-V4 | 40.52 | 21.5 | 0.02164 | 0.2844 | 95.12% | +0.035% |

1. Stage only `qwen4-35b-a3b-iq5r-v4-df2-1215.rad` initially on World7.
   Pin file hash and compatible StillDeadcode runtime. Benchmark there
   before deciding how to integrate .rad loading, rotations, expert
   kernels, sharding and graph support into vLLM.
2. Start TP1 with disk Engram, INT8 KV and bundled DFlash2 width 3.
   Smoke coding and tools, check dispatch and compare draft off if supported.
   Run warm 8K at concurrency 1 and 4, then 8 if useful. Extend finalists
   to 32K and 128K and TP2 when available. Record active versus queued
   requests, individual and aggregate TPS, TTFT, inter-token latency,
   acceptance, VRAM, usable KV capacity and host RAM.
3. Use the upgrade smoke and #52 control below for matched MXFP4 requests.
   Report engine, KV, Engram and draft differences. This compares whole
   systems and cannot isolate the effect of weight format.
4. Prioritize StillDeadcode GDN and QSA work below, then DFlash2 width
   and graph geometry, HyperConnection kernels, TP collectives and KV
   options including rotated 6/4-bit caches where supported. Bring over
   transferable improvements with matched controls. Keep the wider
   upstream list, expert offload and Muse queued.
5. Defer IQ4R, IQ4R-S and IQ4R-L to occasional speed or capacity checks,
   especially if IQ5R constrains TP1 context or concurrency. IQ5R-S is
   optional. Avoid a full format sweep.

## Earlier GPU backlog, pending workstation release

1. Compare original and upgraded images under identical launch conditions.
   Smoke existing Qwen3.8, then World7 AMD Qwen4 Quark MXFP4 W4A16 with
   BF16 disk Engram, FP8 KV, no general CPU offload. Keep official FP8 as
   reference. Compare TP1/TP2, eager/graphs and DFlash2 off/on. Record image,
   revisions, dispatch, correctness, memory and restart variance.
2. Profile before importing. Upstream numbers below refer to
   [vLLM pull requests](https://github.com/vllm-project/vllm/pulls).
   Recheck state and dependencies at trial time. Prioritize #72063 skinny
   GEMM against stock and R4D by geometry, #75354 TP2 PCIe BF16 reductions
   through 8 KiB with graph and fallback checks, #75580 draft graph sizing,
   #75796 strided GDN gates. Check #71787 vocabulary sharding, FP8 vs BF16
   drafter, acceptance by position and width, verification and native MTP.
3. Diff StillDeadcode/radiance 2.11.0 (127f1647) against pin 451b1368.
   Review MXFP4, graph, GDN and attention kernel changes selectively.
   GGZ14/vllm-mxfp4 GitHub head d6162425 matched prior audit. Cross-reference
   Matrix Hail Mary and retain failed experiments in the performance catalog.
4. Screen #71834 only on Triton attention, #67036 on QSA, #71825 for
   compatible FP8 prefill. Compare Engram overlap #66941, buffered, direct,
   io_uring and RAM where feasible. Measure cold/warm NVMe reads, pressure
   and usable host memory. Require restoration correctness before host KV.
5. Stable candidates only: boundary test 8/32/64/128/256K total tokens,
   C1/2/4/8/16, active vs queued, repeated prefixes and fresh coding/tools.
   Compare dual independent TP1 if useful. Record TTFT p50/p95, ITL, input,
   per-request and aggregate output TPS, preemptions, memory and stability.
6. Later evaluate [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
   and #75801 for matching TP2 block-FP8 shapes only. Verify checkpoint,
   vision, draft and tool compatibility. Defer Spark #71786/#71785 and CPU
   MXFP4 #71841 absent evidence of applicable dispatch.

Keep isolated timings separate from serving results. Reuse prior receipts
where inputs and paths are unchanged. Escalate any divergence with a minimal
reproducer to the independent correctness lane. Run applicable final release
gates before promotion. Use dedicated World7 scratch, check free space before
builds and remove only owned disposable outputs. Never prune shared caches.

## First source migration checkpoint

Run `python tools/audit_overlays.py --source /audit/src --out /audit/fresh`
with the clean 0.35 checkout and a new output path in the existing 0.34
fixture image `sha256:cbc907d1142bbdd040c57258c0d3d74b2b9aaba41dc520533509bee9cd1b4735`.
Use CPU-only runc, no devices or network, read-only image and repository,
3 GiB memory with no swap and two CPU cores. Only scratch should be writable.
This checks patch application and repeatability against source, not installed
0.35 dependency compatibility. No hardware qualification.

Initial audit found 11 failures among 37 scripts. The second passed 33
including repeat application, with no syntax errors. It covered the new
ROCm dispatch import, GDN checkpoint fallback, moved AITER module, copied
BF16 MTP layer config, verified-width accounting, manager-based KV sizing
and corrected XGrammar fixture location. MTP subsequently applied in a
clean focused replay preserving the async copy handle alongside each row.
At that checkpoint the remaining failures were coordinated mmap registration, rank-sharded lifecycle
and restore policy. Investigate manager ownership and draft block retention
before changing those contracts. See the next checkpoint for the disposition.

## CPU migration checkpoint

The clean 0.35 release source passed all 37 Dockerfile overlays, each
reapplied once (74 successful invocations and zero Python syntax errors).
The source audit used the fixture digest above. The existing 33 PR CPU
checks passed. Reproduce with the repository mounted at /repo, working
directory /repo, the exact upstream checkout at /audit/src and a fresh
output path. Run the audit command above and `python tools/radiance.py test pr`.
Development and patch images now also include the Quark MoE and request
whitespace overlays. The development image restores the FP8 sidecar.
Control-plane validation checks identical ordered patch lists.

- v0.35 CPUOffloadingSpec allocates nonreplicated private mappings per
  logical rank. Do not shard a private mapping again. The legacy opt-in
  still rejects replicated TP layouts. The historical split-span planner
  remains available for old fixtures. The private mapping is upstream's
  default for nonreplicated workers, even with the Radiance flag off.
- Keep coordinated synchronous pinning and per-handle rollback. Preserve
  upstream deferred setup and cancellation separately. ROCm setup remains
  synchronous. A CPU replay of the generated cleanup branch verified reverse
  unregister order for both owners, repeat cleanup and missing-handle refusal.
- Draft marking now belongs to KVCacheLayerConfig. Projected window drafts
  use DFlashSlidingWindowManager. Check the in-flight rejection margin and
  ordinary sliding-window retention separately. Preserve the duplicate-load
  guard and shared-prefix recomputation. Actual host KV restore is pending.

At this checkpoint only source checks had run. See the installed wheel results below.
Build the source Dockerfile first, with a distinct candidate tag. Check
wheel versions and installed imports before the model smoke tests. Keep
the original Qwen4 stack on the old commit until its separate reconciliation.

## Build preparation on the existing ROCm 10 stack

The local 0.34 runtime used for a CPU-only wheel build is
`magiccodingman/vllm-radiance@sha256:bb1989fbfd55f2c5c7b862c6ac75e7e29d6f5fa1a28855f0b06cf6cb4f166069`.
The pristine 0.35 ROCm requirements resolved against that runtime with
Transformers 5.18.0. Only the following distributions changed. SHA-256
values describe the observed Linux x86-64 Python 3.12 artifacts.

| Distribution | Version | SHA-256 |
|---|---|---|
| xgrammar | 0.2.9 | 3326c9fb5864922fde7b52efea9c7e83b91a8f5bf81dbb5f5164d23410dfdae4 |
| compressed-tensors | 0.20.1 | 15307c904904219cafcb57d55f16b1bd6baf108d0421b65dfa79eece01672382 |
| tensorizer | 2.12.1 | 20c765c5c71d2db3eaa7f9af53620d00d79659b3a98100e93ed508fa69b0d441 |

A hash-checked temporary install imported all three and compiled compact
JSON via XGrammar. This is a dependency smoke check only. For rebuilds
use the pinned source fetch and wheel steps in Dockerfile.dev with the
base digest above. No GPU device mapping is required for compilation.
Torch CMake discovery fails without librocshmem.a. Restore the matching
ROCm 10.0 full image archive (SHA-256
`aa5c211e50520225ef887ca52e298ea577b8beeaca8e3c9f150c5db7be994e43`)
in the build stage only. The Torch 2.13 header fix in upstream CMake
also invokes patch, now explicit in both builders. The compiler selected
gfx1201 and enabled RDNA4 Octave objects. This does not enable a serving
backend or establish its performance.

## Installed wheel checkpoint at 168ee27b

The CPU-only builder completed 105/105 native steps for gfx1201, including
the final HIP link. The resulting wheel was
`vllm-0.35.0-cp312-cp312-linux_x86_64.whl`, 65,519,625 bytes, SHA-256
`92058a8360669cb8d82fdb6cf7cdd5a20a817ed81e0426f40b5af070327aeb5a`.
The build used Rust 1.95.0, CMake 4.5.1, Ninja 1.13.2, pybind11 3.1.0,
two parallel jobs and 14 GiB RAM with no container swap. Use the original
image digest for rollback. No active service or tag changed.

The wheel and three dependency wheels were installed offline in a disposable
copy of the base above. The 37 source overlays ran in Dockerfile order.
The following checks passed without GPU devices or a model load.

- pip check and version 0.35.0 assertion
- Native imports of vllm._C and vllm._rocm_C
- Installed KV layer grouping and retention regression
- XGrammar per-request whitespace, JSON escapes and termination

The optional torchcodec decoder was absent during both checks. Image/video
decoding was not tested. These results cover a wheel overlay on the existing
stack. They do not certify a clean full Dockerfile rebuild, a production
image, the separate Qwen4 payload or device execution.

To repeat on the workstation, set W to the retained World7 scratch
directory `/mnt/world7/Scratch/radiance-helper-v035-01`. The directory
contains wheels, checksums, install.sh and build logs. Run from this
checkout with the original image present locally.

```sh
(cd "$W" && sha256sum -c wheels.sha256)
docker run --rm --runtime=runc --network none --cpus=2 \
  --memory=6g --memory-swap=6g -v "$W:/work:ro" -v "$PWD:/repo:ro" \
  --entrypoint /bin/bash \
  magiccodingman/vllm-radiance@sha256:bb1989fbfd55f2c5c7b862c6ac75e7e29d6f5fa1a28855f0b06cf6cb4f166069 \
  /work/install.sh
```

## Deferred TP2 experiment — Flash-Next and Quark expert offloading

Stage 2E below covers only single-card Qwen4 IQ5R. Keep the following
two-card work deferred until both workstation cards are available
and authorized. Keep serving defaults and MXFP4 support intact.

1. Start with [Qwen3.8 Flash-Next IQR-V4](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4)
   on TP2. Recheck the model revision, host headroom and published recipe
   before staging. Track Qwen4 Air as a possible follow-up only if released
   with a compatible architecture and weights.
2. Use the separately compiled [StillDeadcode reference](https://codeberg.org/StillDeadcode/radiance/src/commit/127f164786e107d2c93c7021d9711db1c06a4a43/docs/GUIDE.md)
   first. Its tiered implementation has no local hardware result yet.
   Reproduce the published settings, then compare dynamic hot-expert
   migration with profile-guided pinning under the same memory budget.
   Start with `placement: expert_tiered` and `host-pool-mib: 12288` total
   across ranks. Verify actual residency and transfers. Use a resident
   control only where the weights fit.
3. Prioritize pinned RAM. Test `weights-disk-tier` separately as optional
   overflow, verifying physical reads independently of disk Engram and KV.
   CPU execution is a separate experiment restricted to compatible rotated
   INT8 experts and supported CPUs. Do not assume IQ5R eligibility.
4. Screen short and long prompts at C1, C4 and C8. Record active requests,
   TTFT, per-request and aggregate output TPS, draft acceptance, expert
   migration, PCIe traffic, host pressure and usable KV capacity. Hold KV,
   Engram and speculation fixed within each comparison. Use the measured
   tradeoffs to decide which mechanisms merit a vLLM port.

For a separate Qwen4 Quark MXFP4 control in that later window, keep
zero weight offload as the default. Compare [v0.35 parameter selection](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/offload.py)
using a small per-GPU UVA budget with `--cpu-offload-params experts` and,
where supported, grouped asynchronous prefetch with `--offload-params experts`.
Verify actual selected tensors, packed weights and scales, ROCm support and
native dispatch. Parameter selection alone does not imply hot/cold expert
routing or CPU computation. Keep FP8 KV, Engram placement and draft settings
fixed. Measure output quality, VRAM recovered, host RAM, PCIe traffic, TTFT,
decode TPS and sustained active concurrency. Then spend recovered VRAM on
KV and check whether extra context or concurrency justifies the latency cost.

## Integrated candidate and preservation audit, 2026-12-19

The earlier bare wheel checkpoint above is superseded for integration.
Both source builders run the [pinned port](../../upstream/vllm-qwen4-v035/README.md)
before compilation. The development path reinstalls even at equal package
versions. All three image paths require Qwen4 runtime markers. The patch-only
image cannot upgrade a bare wheel. The original separate recipe, model
directories, profile defaults and historical receipts are preserved.

| Existing work | 0.35 disposition |
|---|---|
| !56 at 6c8a03b3 | Preserve RDNA4 Quark expert packing, startup-memory changes, guarded W4A16 and stock controls. PR #52 extends the opt-in guard to qwen4_exp. Native TP1 dispatch observed on 40 layers. TP2 pending. |
| !57 at 8ee3ec66 | Restore released MoE via #71659 including native tokenizer, renderer, reasoning, tools, QSA/GDN and upstream Transformers config translation. AMD PLE imports the shared disk implementation from the nvidia package. Retain RAM, direct reader, scoped seccomp and default native MTP. |
| Decode work at 40f2015e | Carry ROCm DFlash2 feature taps and config in the compiled source. Preserve optional draft settings, explicit parser finish and raw completion behavior, LFM3 native precision, JSON filter, open-object and opt-in Int64 handling. Do not transfer historical TPS. |
| Current deployment | No tracked Helm or Kubernetes manifest found on this base. Existing Compose profiles and entrypoint retained. Check external manifests against the changed CLI before deployment. |
| Builder work | Compared top-level runtime Python and Docker recipes against 7df0c1c932b43e7a853fbee6d86491c599d3209d. The serial GDN eager-only experiment in radiance_gdn.py belongs to the separate correctness branch. Reconcile its reviewed successor at integration. |

### RDNA4 watch list and decisions

- [StillDeadcode 2.11.0](https://codeberg.org/StillDeadcode/radiance/commit/127f164786e107d2c93c7021d9711db1c06a4a43)
  changed 246 libr4d files since 451b136. The exact old adapter at e8de4bc
  calls FP8 KV prefill and decode in r4d_module.hip. The maintained paged
  unit dropped those exports and FP8V4 exports. The adapter now checks
  the FP8 and BF16 symbols before compilation. Preparation passed on the
  pin and failed on 2.11 at the FP8 prefill symbol. Test GDN scan separately
  (waves per EU 1–6 and vector type change). Keep legacy heads a3e4833
  and aa458de as history, not substitutes for the maintained source.
- [GGZ14](https://github.com/GGZ14/vllm-mxfp4) d6162425 and
  [Codeberg](https://codeberg.org/ggz14/radiance-vllm-mxfp4) df0af7cf
  remain separate. Retain the #60 startup adaptation. #59 targets v0.32.
  Compare host embedding and RAM changes against existing Engram, without
  importing a second loader. [machddev](https://github.com/machddev/radiance-r9700-qwen4)
  6258fac456616aa55c78df2d164c8099695f2a24 uses different KV and topology.
  Terrydaktal was unavailable. Keep the conformance source hashes.
- [AITER](https://github.com/ROCm/aiter) a889e066 remains a watch head.
  Check #7069 speculative state and #7637 atomic split-K tail correctness
  only on matching dispatch. #7564 targets gfx950. Retain 0.1.26 here.
- vLLM cde8b75cbcdb2f8b434468b9b739845c24c6863a is a comparison point.
  [Dual-R9700 RFC #72498](https://github.com/vllm-project/vllm/issues/72498)
  reports W4A4 with MTP3. Compare the #72613/#72625 FlyDSL pair separately
  from W4A16 and DFlash2. Do not adopt the withdrawn device ordering advice.
  Review #74920 QSA short causal path, #74287 HyperConnection and #75354
  small reductions by applicable shape. #72527 targets a registered host
  table absent from the release. Imported its merged prerequisite #59848
  and #72527 together. Verify both exact host allocation and UVA values
  with test_ple_pinned_embedding_loads_on_cpu_and_looks_up_through_uva
  on hardware before a full RAM load. The upstream 26 GiB potential
  saving at TP2 with AMD BF16 is unmeasured here.

### Installed CPU receipt at 630db1c5

33 PR checks passed. The combined source audit applied all 40 overlays
twice before the host-table addition. The final source tree matched the
[port manifest](../../upstream/vllm-qwen4-v035/README.md). All 106
native steps completed on the pre-host-table source. For the offline
fixture, wheel unpack/pack replaced just the matching Python module
vllm/models/qwen4_exp/common/ngram_embedding.py with the final source
after checking the old bytes. No native objects changed. Integrated
wheel SHA-256 is
`a61b4bffc16aa3a2f337f7ea56ca82c6146664e37d3c182e1f67ff8661d695dd`.
Normal source builds apply both host patches before wheel compilation.

All 40 installed scripts ran in order. Dependency checks, compiled imports,
AMD model and MTP imports, both checkpoint config reads, KV restore regression,
XGrammar isolation, raw grammar, seven stream-finish cases, twelve AMD tokenizer
replays and four mocked host-table tests passed. Direct reads including a
duplicate, block crossing and EOF matched bytes with **pread**. No io_uring
claim. No GPU, real pinning, model weights, full Docker image, vision decoder,
serving rates or release gates exercised. Optional torchcodec was absent.

To repeat the offline fixture use the previous CPU docker command with
`integrated.sha256` and `/work/qinstall.sh` instead of the earlier checksum
and script. Add these read-only mounts before the image name.

```sh
-v /mnt/world7/AI/Models/Qwen4-35B-A3B-Quark-MXFP4-amd:/model:ro \
-v /mnt/world7/AI/Models/Qwen4-35B-A3B-FP8-Qwen:/fp8:ro
```

### Compose CLI compatibility

Rendered with Docker Compose v5.1.2 and an empty env file, then passed
commands to the installed wheel's make_arg_parser and validate_parsed_serve_args.
Default Qwen, LFM3, Quark MoE, Qwen4 MTP1 and the documented Qwen4 DFlash2
TP2 width-three override passed. Included the entrypoint's fixed KV flag
and explicit FP8 weight argument where configured. CPU-only detection stopped
in DeviceConfig without a device. Set current_platform.device_type to cuda
in the parser process only. This checks syntax, not engine construction,
actual dispatch or the end-to-end entrypoint. The Docker Hub examples also
contained a removed drafter key absent from the installed SpeculativeConfig.
Removed it from seven examples. Historical unpadding gains do not transfer.

### Image variants

The source, development and patch recipes now share the maintained RDNA4
revision argument, legacy ABI pin and version. Control-plane validation
compares the defaults and requires each image to carry the current opt-in
platform probe. Copying the probe enables no RPC or runtime override.
The wheel metadata already pins compressed-tensors 0.20.1 and tensorizer
2.12.1. Dockerfile.dev-aiter is an archived 0.28 experiment, excluded from
the 0.35 build matrix. Reuse its historical checkout only for reproduction.

### Local development image

The workstation candidate `radiance-helper:verified035-a48b6e6a` has local
image ID `sha256:023237005112cfa97ab067462c69ac0b72a4c68112d3d0045b317c66deabf2e8`.
Its version and revision labels were set explicitly as in CI and checked
against VERSION and a48b6e6ac202375b99d1dd3b601b723344beff2b. Use those
labels for local builds too. Later overlay recipes default to an unknown
revision instead of inheriting an unrelated release identity.

This exercised Dockerfile.dev's final stage on the 0.34 base digest above
with the verified wheel directory as a named context and pip offline.
Retained World7 inputs are Dockerfile.offline-wheel, integrated.sha256 and
integrated-wheels. Reproduce from a48b6e6a with W set as above.

```sh
(cd "$W" && sha256sum -c integrated.sha256) &&
docker buildx build --build-context verified="$W/integrated-wheels" \
  --build-arg BASE_IMAGE=magiccodingman/vllm-radiance@sha256:bb1989fbfd55f2c5c7b862c6ac75e7e29d6f5fa1a28855f0b06cf6cb4f166069 \
  --build-arg BUILD_JOBS=2 --label "org.opencontainers.image.revision=$(git rev-parse HEAD)" \
  --label "org.opencontainers.image.version=$(cat VERSION)" \
  -f "$W/Dockerfile.offline-wheel" -t radiance-helper:reproduction .
```

The build compiled libr4d and the MXFP4 extension and passed pip check.
With no GPU devices, the resulting image imported both native vLLM modules,
fs_io_C, AMD Qwen4, host registration, MXFP4 and the platform probe.
All four paged attention bindings were callable. All five parser checks
passed with the device type supplied as above. This does not exercise
the release compiler build, generate tokens or establish hardware parity.

### GitHub PR #52 — Qwen4 Quark expert experiment

[MrBabylonian's original commit](https://github.com/magiccodingman/vllm-radiance/pull/52/commits/2f7e0af2f44e0a7f5fd8a1f2a4f49badb68e575e)
is a parent of d176d4f2. Preserve ancestry by merging without squash or
rebase. The image a48b6e6a above predates this change. Rebuild or apply
Dockerfile.patch before running. The follow-up migrates the known old
dispatch body and refuses unknown variants. On a disposable copy of the
image the migration and fresh 0.35 Quark module produced identical bytes,
reapplication was unchanged and the mocked dispatch check passed.

Use the existing Qwen4 experiment env file with the AMD Quark model,
a distinct served name, BF16 disk Engram and the verified drafter.
Set the drafter backend inside the speculative JSON as suggested in #52.
The target backend alone does not specify the draft backend.

```dotenv
QWEN4_SPECULATIVE_CONFIG='{"method":"dflash","model":"/models/qwen4-dflash2","num_speculative_tokens":3,"draft_tensor_parallel_size":2,"attention_backend":"TRITON_ATTN"}'
```

```sh
docker compose --env-file "$QWEN4_EXPERIMENT_ENV" -p qwen4-quark-test \
  -f docker-compose.qwen4.example.yml \
  -f docker-compose.qwen4.dflash2.example.yml \
  -f docker-compose.qwen4.quark-dflash2.example.yml config
```

For the stock comparison set RADIANCE_QUARK_MXFP4_MOE=0 with all else
fixed. Confirm actual loaded expert classes, activation precision and
draft backend, then run the installed oracle and matched tool and decode
checks. TP1 and TP2 in the dispatch test are mocked. No GPU result from
the contributor transfers automatically to this build.

## PR #52 checkpoint — retained MXFP4 control and kernel tests

Stopped at GitLab `codex/radiance-upgrade-performance` runtime commit
`a31d3fdb03e9ef4aecca884a7c63f76626f7a00f`. Goal cleared. No jobs queued.
Resume only after explicit workstation GPU authorization. Leave ai-deploy
and the separate correctness branch alone. No production changes.

1. Verify assigned PCI devices, available memory and ownership. Preserve
   the labeled pre-PR image above as rollback. Build a new uniquely tagged
   candidate from Dockerfile.patch over that exact image with the source
   revision label. Never benchmark the old tag as PR #52. The 33 CPU
   checks, migrated versus fresh module comparison and mocked gate passed.
   Both Compose variants rendered correctly. Actual kernel selection and
   performance are open.
2. Run the installed native oracle, then verify stock versus W4A16 on the
   AMD checkpoint with FP8 KV and BF16 disk Engram. Hold AITER and prompt
   shapes fixed. Check actual class, tools and generation before timing.
3. Compare target-only, MTP depths 1/2/3 and DFlash2 width 3 with the draft
   backend above. Use TP1 first if only one GPU is assigned, then TP2.
   Record acceptance, output TPS, TTFT and memory. The StillDeadcode TP1
   IQ4R-V4 depth-two result is a lead only.
4. Restrict new community imports in this pass to StillDeadcode. First
   isolate the GDN scan occupancy and vector changes against the current
   pin. Check identical operands, carried states, chunk tails and timing.
   Then evaluate fused QSA key preparation against the existing AMD fused
   path. Check ring wrap, wider chunks requiring a separate tail store,
   selected pages and output parity before measuring prefill and decode.
   Keep only improvements that survive a matched serving comparison.
5. Keep the working FP8 KV path. Assess useful attention changes separately
   from changing storage format. Do not silently substitute INT8 or
   extrapolate Qwen3.x paged results to Qwen4 QSA. Leave other forks,
   offload studies and capacity sweeps outside this initial pass.

### StillDeadcode attention decision

[Upstream 2.0.0 release commit](https://codeberg.org/StillDeadcode/radiance/commit/ddcb9c69bb6c9ff270f8436bd4c059fba88ac6b7)
documents the switch to IQ8R/IQR-V4 whole-model formats and replacement
of FP8 KV with INT8 KV. This predates 2.11.0. It establishes a format
decision, not evidence of a specific FP8 numerical defect or a local fix.
The [2.11 paged unit](https://codeberg.org/StillDeadcode/radiance/src/commit/127f164786e107d2c93c7021d9711db1c06a4a43/libr4d/r4d_attn_paged_h256_gqa6.hip)
uses BF16 or INT8 with separate FP16 key and value scales per token/head.
Our radiance_r4d_attn.py binds BF16 and FP8 E4M3 against the older
451b136 kernel. That path uses head dimension 256, GQA6, block 16.
[Qwen4-35B](https://codeberg.org/StillDeadcode/radiance/src/commit/127f164786e107d2c93c7021d9711db1c06a4a43/docs/QWEN4-35B.md)
uses GQA8 and four-token QSA pages. Preserve the former and evaluate
the latter independently. Do not infer a Qwen4 bug from the ABI mismatch.

## Approved campaign and authorization boundaries

Stage 2 authorized on workstation GPU 1 only (PCI 0000:18:00.0).
Continue on codex/radiance-upgrade-performance in the separate helper
checkout. No ai-deploy, production changes or interaction with Builder's
worktree. Preserve all existing defaults. Each hardware stage requires
an explicit device assignment and a fresh ownership and memory check.

### Stage 1 — workstation CPU, storage and offline builds

- Pin IQ5R-V4 DF2 1215 in World7 AI/Models, verify content and prepare
  StillDeadcode's own engine independently as the reference. Keep large
  scratch on World7. Preserve the previous image and clean disposable builds.
- Reconcile vLLM 0.35, the watch lists above, GGZ14, machddev and AITER.
  Prioritize Engram reader and graph metadata, DFlash2 graph sizing,
  short QSA, strided GDN, HC, skinny GEMM and small TP reductions.
  Reuse earlier measurements. Avoid overlapping implementations.
- Begin native IQR support with .rad parsing, quantization and rotation
  references, model mappings, MoE, TP, draft and disk table preparation.
  Prepare offline kernels, optional INT8 KV, configuration and container
  changes where compatible. Keep FP8 and Quark paths available.
- Prepare lightweight matched benchmark commands, CPU tests and a
  handoff identifying what still needs real hardware. An independent
  reference engine run cannot qualify the vLLM integration.

### Stage 2 — one authorized R9700

[TP1 screening receipts and reproduction](../../benchmarks/results/20261219-helper-tp1/README.md)

Measure native StillDeadcode IQ5R first. Run the upgraded image smoke,
MXFP4 stock and #52 W4A16 with and without DFlash2, then integrated
IQ5R when ready. Use the metrics above plus prefill rate and NVMe reads.
Screen graphs, speculative width, KV dtype, GDN, QSA, HC, disk reader
and memory allocation one change at a time. Use coding, tools and chat.
Probe 8K C1/2/4/8, 32K C1/2/4 and optionally 8, 64K C1/2 and optionally
4, 128K C1 and optionally 2, 256K C1 if feasible. Include output in
context budgets. Stop at practical limits. Try four-bit alternatives
only when useful. Save commands, immutable identities and raw results.

### Stage 3 — two authorized R9700s

Measure IQ5R TP2 sharding, PCIe collectives, expert execution, verification
width, KV allocation, long contexts and concurrent agents. Test host KV
only after restoration passes. Compare TP1, TP2 and two independent TP1
instances under matched total load with shared RAM and storage accounting.
Extend through C16 and 256K or beyond where useful. Identify sustainable
active capacity, latency and throughput choices. Keep hardware claims
separate from projections. Defer expert offloading and Muse until core
comparisons are available. No automatic promotion.

### Stage 1 source reconciliation and handoff

Use the [IQ5R preview runbook](../../upstream/iqr-preview/README.md)
for immutable identities, CPU results, build instructions and GPU entry
points. Initial code ad3cec34. CPU-only PR plan passed 34 checks.

At vLLM comparison head f943c94721223f4f11613370a8c01f832943f471,
the 0.35 image already contains both #62675 query-start tail fills and
the pinned allocation work. The current #69479 head
428137d634f5bd2858dd2c000721768b5b87213d diverged from the imported
7bbf3d4b and includes a main merge. Device support, staging, staged reads
and sequence-parallel embedding slices are already present. Preserve the
local integration and its tests. #66464 still points at the imported
4b93f3bd425e6e021250644e66deeaca50709812. #66941 at
781b1a7880c5ff62db0ff0cc49a4b27a161acb55 modifies NVIDIA paths. The
[previous comparison](../../benchmarks/results/20261204-qwen4-candidate/engram-prefill-overlap-comparison.json)
saw under 100 ms TTFT change with 35–50% extra storage reads on one
pair per prompt length. Defer another port pending a relevant change.

#72063 at 95684d0e03b4586d8f8ed7c617bf50bc27006e34 is a default
change. Compare explicit VLLM_ROCM_USE_SKINNY_GEMM=0 against stock
instead. #75354 at 44bbe087c47f1c3c622c80becb9ef65c619ba7b7 conflicts
with the existing communicator. Reserve for TP2 and measure small BF16
reductions before a compiled extension change. GGZ14/vllm-mxfp4,
machddev/radiance-r9700-qwen4 and AITER heads matched the earlier audit.
The standalone QSA key fusion has a ring-tail store dependency. Compare
its native paths with the existing vLLM ops/qsa_prepare.py before
porting. The optional short causal QSA patch is a separate experiment.


## Stage 2 handoff — single R9700

The [TP1 results and receipts](../../benchmarks/results/20261219-helper-tp1/README.md)
cover native and integrated IQ5R, stock and native Quark, DFlash2,
disk reads, graph capture, concurrency, cache and operation screens.
Use the [preview launcher](../../upstream/iqr-preview/run-tp1.sh) only
with a current workstation GPU 1 grant. No release profiles changed.

Keep IQ5R first for coding tests. Carry width seven with a 2304 block
and width three as the capacity control. Preserve native Quark for its
smaller loaded footprint. Keep fused HC experimental because outputs
changed. Leave the current scan in place. The single-card screen
reached 256K total at C1. Submitted concurrency is not guaranteed
simultaneous service. This is preliminary performance evidence.

Next hardware stage requires explicit authorization for both cards.
Check TP rank slicing and per-rank memory before timing. Prioritize
the two coding prompts and a long concurrent prompt before broadening.
Keep Next Flash expert offload separate and defer deployment changes.

## Stage 2B — IQ5R single-card optimization

Workstation GPU 1 only, same draft !113. Primary capacity question:
how many independent agent turns can make progress together at
**128,000 total tokens each**, including reserved output? Treat 256K as
a stretch case. Record submitted, waiting, running, simultaneous decode,
TTFT, output throughput, preemptions, cache reuse and memory separately.
Do not count a completed queue as simultaneous service.

1. Refresh upstream and reconcile independently with Builder at integration.
2. Extend the existing TP1 screen. Start with cold independent histories,
   then immediate repeats and realistic shared-prefix coding/tool turns.
3. Screen HC fusion, causal QSA and the remaining GDN pipeline. Preserve
   the prior neutral scan finding.
4. Screen DFlash2 widths, draft graph sizing, FP8 and mixed precision
   against original BF16. Consider adaptive width only with a measured case.
5. Profile expert, dense and integration costs before changing kernels.
6. Check graph buffers, device KV and INT8 feasibility, disk staging and
   retrieval. Host KV needs restoration evidence before deployment.
7. Measure queueing, scheduling, structured output and agent prefix reuse.
8. Combine useful changes, publish reproducible interactive, agent,
   throughput and long-context candidates with catalog, evidence, PDF
   and a two-card handoff. Keep other formats and production untouched.

### Refresh at 9f815816

Upstream vLLM advanced from f943c947 to
[4ad0b865](https://github.com/vllm-project/vllm/commit/4ad0b8659f1b8583722b5b0ca9e1d2fc05e669af)
by one Muse recipe (#75897). No runtime update warranted. Remote heads
for 74287, 74920, 75580, 75796 and 66941 still match the preview and
Stage 1 pins. StillDeadcode 127f1647, GGZ14 d6162425, machddev 6258fac4
and AITER a889e066 are unchanged. The mounted RadixArk checkpoint
contains 81 BF16 tensors. Its block size is eight including the anchor.
Compare widths 3, 5 and 7 within that geometry.

### Stage 2B checkpoint

The [single-card catalog](../diagnostics/IQ5R_TP1_PERFORMANCE.md)
and [measured profiles](../../benchmarks/results/20261220-helper-iq5r/profiles.json)
record the operating points. Width three reached eight concurrent short
coding requests. At 128,000 total tokens per request, two independent
histories overlapped. Four shared histories retained useful headroom.
A fifth shared branch fit with a different prime. Preserve the width
seven interactive control. These are experimental measurements without
a change to serving defaults. The next hardware step is the two-card
handoff in the [evidence notes](../../benchmarks/results/20261220-helper-iq5r/README.md).

## Stage 2C — one global IQ5R configuration

Use only workstation GPU 1 in this helper worktree. Start with BF16
DFlash2 width three. Keep production settings and other formats intact.
Prefer one global configuration across interactive and concurrent use.

1. Refresh upstream and capture warmed C1/C2/C4/C8 coding bursts, review
   and target/draft timings. Compare widths 3/4/5/7 at 4 GiB FP8 KV.
   Keep HC enabled and original PyTorch expert routing for the comparison.
   Hold the block at 2304 for 3/5/7 and use 2240 for 4 to respect QSA.
2. Profile target verification and expert operations before choosing
   fusion changes. Investigate FP8 causal QSA and direct Engram reads.
3. Test cache and graph allocation, scheduler admission and prefix
   retention. Probe 12–16 short agents, three unrelated 128,000-token
   contexts and six shared branches where feasible. Preserve the 256K
   stretch path. Report queued and simultaneously decoding separately.
4. Check local OpenAI-compatible API behavior and streaming overhead.
   Retain useful experiments, document evidence, one recommendation
   and a two-GPU handoff on !113. These are performance screens.

Kickoff remote heads on December 20 matched Stage 2B, including
vLLM main, PRs 74287/74920/75580/75796/66941, StillDeadcode, GGZ14,
machddev and AITER. Keep the current runtime pins.

### Stage 2C handoff · 2026-12-20

[Evidence](../../benchmarks/results/20261220-helper-stage2c/README.md)
· [One experimental setting](../../benchmarks/results/20261220-helper-stage2c/global.json)
· [Catalog](../diagnostics/IQ5R_TP1_PERFORMANCE.md#tp1-09--width-and-actual-admission)

Keep IQ5R V4 with BF16 DFlash2 width three across workloads.
Use `bash upstream/iqr-preview/run-tp1.sh global` on the authorized
workstation card. W7 remains a comparison. Eight short, two independent
128K or four shared 128K are starting workloads. Check prefix residency
before admitting additional branches. Single-request 262,144 fit was
observed. No host restore, expert offload, production promotion or
release-quality claim. The first follow-up variable is the effect of
the context ceiling on short graph execution.

After explicit dual-GPU access, validate both rank layouts and
collectives with the same IQ5R file. Repeat the matched short and
128K independent/shared workloads before increasing cache allocation
or concurrency. Keep actual decoding overlap, TTFT, cache utilization
and preemptions in the receipts. Compare two independent TP1 engines
only after TP2 is stable. Coordinate changes with AI Deploy Builder
before reconciling branches. Leave alternate bit bands, Next Flash
offload, and other model experiments in their existing later stages.

### Stage 2D · GPU 1 performance recovery

On the same draft MR, compare short-ceiling and long-ceiling with
the Stage 2C global settings. Time the target and BF16 DFlash2
separately, using a separate profiled replay after uninstrumented
measurements. Investigate context, memory, graph dispatch and experts
according to measured cost. Use matched prefill and streaming controls
for promising changes. Retain one experimental default and the 256K
path. No other hardware or changes to production defaults.

#### Stage 2D handoff

[Results and rejected alternatives](../../benchmarks/results/20261220-helper-stage2d/README.md)
· [Catalog](../diagnostics/IQ5R_TP1_PERFORMANCE.md)
· [Pinned candidate](../../benchmarks/results/20261220-helper-stage2d/global.json).

Keep one offline IQ5R TP1 candidate. Use `global` with stable sort
and four-lane gather, DFlash2 BF16 width 3, sparse QSA, 16 direct
readers, 4.5 GiB FP8 KV, eight slots and 262,144 total tokens.
`global-control` retains Stage 2C. No production configuration changes.
A 12-way short boundary consumed 98.7% KV. Independent long prompts
and shared branches have very different costs. Prefer shared history
for parallel agents where the input really matches.

For future work, isolate the slow-to-fast target replay transition
with a passive device timeline on the same engine if available.
Preserve the before and after short panel and instrumented controls.
Avoid further ceiling sweeps. Retain the existing two-GPU plan for
a separately authorized window. Recheck transport ownership and
rank-local shapes before extending the TP1 optimization.

Use `bracket-ceiling` as the small discriminator for slow startup.
The host wait after target replay helped early solo decode but
offered no advantage once plain replay reached full rate.

## Stage 2E · TP1 IQ5R expert placement

[Evidence](../../benchmarks/results/20261220-helper-stage2e/README.md) ·
[Manifest](../../benchmarks/results/20261220-helper-stage2e/ram.json) ·
[Performance catalog](../diagnostics/IQ5R_TP1_PERFORMANCE.md).

For the next single-card agent performance comparison use
`bash upstream/iqr-preview/run-tp1.sh ram-global` on the specified
workstation card. The launcher holds DFlash2 width three, FP8 KV and
the 2,048-token scheduler batch fixed. It maps 1,536 cold expert pairs
from host memory and recycles inactive device slots on the target
stream. The 7,808 MiB KV pool admits 16 short agent jobs together.
Use `global` to return to the eight-slot resident control. Neither
command modifies the installed service or checkpoint.

Keep this experimental. At equal scheduling geometry, the short
matched controls preserved text. Changing admission at 16 submitted
changed text relative to the queued resident control. Resolve that
qualification question together with the separate correctness work
before a release decision. Carry the workload mix to TP2 first with
resident weights. Only compare offload when additional KV or a larger
target justifies it. Recreate placement from rank-local routes and
validate buffer ownership and graph order on both ranks before reuse.

## Stage 3 · ai-deploy follow-up

The later dual-card authorization supersedes the earlier workstation
deferral for this server only. The [dual performance catalog](../diagnostics/IQ5R_TP2_PERFORMANCE.md)
and [run receipts](../../benchmarks/results/20261220-helper-stage3/README.md)
cover the merge from 3187578c, amended v0.35 image, guarded Quark W4A16
dispatch, IQ5R TP2, exact transport and the CPU placement trials.
Use the resident control with width three as the research starting point.
Retain the main corrections and the production baseline. The prefetch
trial hit a GPU hang. Do not retry it as a routine capacity experiment.
No release qualification, host KV restoration approval or promotion.
