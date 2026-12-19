# vLLM 0.35 upgrade and R9700 performance roadmap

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

## GPU backlog, pending workstation release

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

## Deferred experiment — MoE expert weight offloading

After GPU access returns and the resident baseline is stable, test Qwen4
Quark MXFP4 on R9700 TP1 first, then TP2. Keep zero weight offload as the
default. Compare [v0.35 parameter selection](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/offload.py)
using a small per-GPU UVA budget with `--cpu-offload-params experts` and,
where supported, grouped asynchronous prefetch with `--offload-params experts`.
Verify actual selected tensors, packed weights and scales, ROCm support and
native dispatch. Parameter selection alone does not imply hot/cold expert
routing or CPU computation. Keep FP8 KV, Engram placement and draft settings
fixed. Measure output quality, VRAM recovered, host RAM, PCIe traffic, TTFT,
decode TPS and sustained active concurrency. Then spend recovered VRAM on
KV and check whether extra context or concurrency justifies the latency cost.
