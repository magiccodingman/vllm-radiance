# Qwen4 IQ5R workstation preview

See the [approved sequence](../../docs/maintenance/V035_UPGRADE.md#approved-campaign-and-authorization-boundaries).
Stage 2 trials are restricted to the explicitly assigned workstation GPU 1.
The experimental Dockerfile patches
vLLM 0.35 for comparisons on its supported checkpoints. It does **not**
register a .rad serving backend. The separate reference runtime is the
first IQ5R performance target. No service or job starts automatically.

## Pins and reproduction

- [StillDeadcode v2.11.0](https://codeberg.org/StillDeadcode/radiance/commit/127f164786e107d2c93c7021d9711db1c06a4a43)
  supplies the standalone runtime, ABI and layout implementation. Keep
  its LICENSE and NOTICE. The host bridge includes its source at build time.
- [IQ5R DF2 1215](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iqr-v4/tree/55a158458c48806f745b01dc5112ec418991bf88)
  is 47,526,395,904 bytes. Verified LFS SHA-256
  d48a182a1ac7d37fa9f31e5588839794c742d21daead681effb4d3267cc5e094.
  Keep README and corresponding recipe beside it. Never treat an index
  check alone as a full payload checksum. Recheck after acquisition or mutation.
- Compiler base radiance-helper:verified035-a48b6e6a
  sha256:023237005112cfa97ab067462c69ac0b72a4c68112d3d0045b317c66deabf2e8.
  Local image identities are recorded below. Inspect the base before rebuilding.
  No container registry publication.

From the helper repository root, set paths and inspect the staged file.

```bash
W=/mnt/world7/Scratch/radiance-helper-v035-01
M=/mnt/world7/AI/Models/Qwen4-35B-A3B-IQ5R-V4-StillDeadcode
D=upstream/iqr-preview
F=qwen4-35b-a3b-iq5r-v4-df2-1215.rad
python3 "$D/radiance_iqr.py" "$M/$F"
python3 -m unittest discover -s "$D" -p test_preview.py
```

Build only when missing or changed. Each reference build uses its own
World7 directory, with no GPU devices, explicit gfx1201, CMake 3.31.6,
ROCm 10.0 clang 23 and no multimedia or PDF input libraries. The upstream
checkout can report five LFS filter changes on this workstation. The raw
bytes matched the pinned Git blobs. Do not rewrite them.

```bash
test -d "$W/sd211" || git clone --branch v2.11.0 --depth 1 https://codeberg.org/StillDeadcode/radiance.git "$W/sd211"
docker build -f Dockerfile.patch --build-arg BASE_IMAGE=radiance-helper:verified035-a48b6e6a \
  --label org.opencontainers.image.revision=9648aa9d3413999d3ccc1d58202b02683ee62dcc \
  -t radiance-helper:pr52-9648aa9d .
bash "$D/build-reference.sh" "$W/sd211" "$W/sdbuild"
bash "$D/check-reference.sh" "$W/sdbuild" "$M"
bash "$D/build-oracle.sh" "$W/sd211" "$W/bridge.so"
docker run --rm --network none --memory 3g --cpus 2 \
  -v "$W/bridge.so:/oracle.so:ro" -v "$M:/models:ro" -v "$PWD/$D:/preview:ro" \
  --entrypoint python radiance-helper:pr52-9648aa9d /preview/check_expert.py "/models/$F" /oracle.so
```

## Host adapter and remaining integration

The pinned RAD1 v2 header and metadata are checked against the SHA of the
14 MiB prefix before interpreting any plane. The format is mixed. Of 21,685
tensors, 20,416 use the five-plane expert encoding. All 40 layers have 256
expert pairs. 10,208 pairs use IQ5R, 32 retain BF16. Names identify protected
experts even where the directory's expert field is -1. Never treat this as
one uniform-stride bank. Keep BF16 outliers on a separate route.

- iq5r_experts.py splits gate and up rows separately and down columns on
  128-wide boundaries. pack_native supplies unsigned packed byte buffers and
  private layout dtype IDs through libr4d's shared host layout hooks. Retain
  their lifetime through device copies. The PyTorch decoded floats are for
  offline comparison only. Never inflate all experts for serving.
- Layer 0 expert 0 produced exact CPU equality with libquant grid_tcq_decode
  for the first and last 128-row runs of both projections (655,360 floats).
  TP2 reassembly matched TP1 at (layer, expert) (0,0), (22,107), (39,255).
  The first packed 16x128 tile agreed with native relayout on both projection
  types at TP1 and both TP2 ranks. Other tiles and GPU arithmetic are untested.
- The 20,480,458,752-byte PLE data plane starts at 82,186,240. A BF16 scalar
  follows at 20,562,644,992. The reference exercised first, last, adjacent
  and duplicate rows. Bind this offset to the existing reader, preserving
  alignment and the 128-byte E4M3 rows. Never reuse AMD BF16 offsets.
- 77 draft tensors include 31 MXFP4 projections and an affine U2 head.
  Boundary reads were finite. Five draft layers tap 19/23/27/31/35, block
  size 8, selector rank 256, selector top-k 16. Verify hidden-state semantics,
  selector and convolution state before connecting the vLLM DFlash2 loader.
  Preserve the 333 vision tensors. The initial screen is text only.
- kv_pair models libgeneric/gen_model_kv_rope.hip. A head record uses
  256 signed K bytes, 256 V bytes and two FP16 scales. Four-token QSA pages
  are distinct from the FP8 attention ABI. Preserve the latter.
- The next vLLM implementation step is a gated FusedMoE method for
  Qwen4ExpSparseMoeBlock. It needs per-rank expert pointer tables, sorted
  routes, FWHT activation scales, protected BF16 routing, workspace sizing,
  stream and graph lifetime. Wire nonexpert projections, PLE and the drafter
  separately. Verify the single-layer result before enabling a full model.
  No fallback from an unknown encoding. Use native StillDeadcode first to
  establish the performance value before committing to runtime coupling.

## Selectable experiments

The four vLLM source patches are Apache-2.0 adaptations of upstream changes
for the installed 0.35 tree. Their SHA256SUMS and CPU checks are tracked.
Build one at a time for comparisons. The combined image is for import smoke.

| Source | Author and pin | Scope and reconciliation |
|---|---|---|
| [74287](https://github.com/vllm-project/vllm/pull/74287) | tanpinsiang fa924e24409059895050d67510ab0f84111e5391 | HC kernels, preserve existing registered ops and workspace gate |
| [74920](https://github.com/vllm-project/vllm/pull/74920) | tanpinsiang c11e9846bf601657932796762fe2f8f17e3fd7a1 | Short causal QSA, retain 0.35 BF16 checks and sparse fallback |
| [75580](https://github.com/vllm-project/vllm/pull/75580) | pbhfcycssjlmm 03986cd915b213aec506b317cee3ed54c5b75761 | Draft-only graph cap, skip PCP, keep target config independent |
| [75796](https://github.com/vllm-project/vllm/pull/75796) | klin-amd 3e379f9f0ceaf220442a750f11c3310ae3530eef | Strided Triton gates with contiguous fallback |
| StillDeadcode 2.11 | 127f164786e107d2c93c7021d9711db1c06a4a43 | Scan only, local vector alias and occupancy hint on top of 451b136, no attention replacement |

```bash
docker build --build-arg TRIALS=74920 -t radiance-helper:qsa74920 "$D"
docker build --build-arg 'TRIALS=74287 74920 75580 75796' -t radiance-helper:preview-035-four "$D"
python3 "$D/build-scan.py" | docker build -f - --build-arg BASE_IMAGE=radiance-helper:verified035-a48b6e6a \
  --build-arg R4D_VERSION=0.5.0+rdna4.451b136.scan211 --label radiance.experimental.scan=127f1647 \
  -t radiance-helper:scan211 .
```

Control image sha256:45227477f526e555e94bffcaef85ed13ef624dd414d0255da29b9cc8aa7e42ef.
Combined image sha256:1e00c0ee0415078424bb11b0cd8eff69be6910ddd0aae58d14348e3e2497d4f4.
Scan image sha256:7613daa5d57c26f045696dec68cafc120abcb5d2856cd4acc3989bf2b8ddfe77.
The combined image imported AMD model, MTP, draft speculator and fused
gating on CPU. Directly importing qsa before model failed a circular import.
Use the normal model entry point. Optional torchcodec was absent.
Verify actual dispatch on hardware. Do not infer stacked performance.

## Hardware handoff

After explicit authorization, use only assigned PCI devices. Bind the
reference model directory read-only at /models and the build at /build.
Set RADIANCE_HOME=/build/radiance_home. Use iq5r.yaml with the standalone
binary. The three-token proposal is the initial configuration, zero disables
drafting. Start TP1 and verify tools, chat, decoding and real disk placement.
Increase max-model-len only when advancing the grid. During TP2 compare width
3 and auto separately. Record memory, active requests, graph and kernel
selection, draft acceptance, prefill and storage counters alongside responses.

Use the same Qwen tokenizer-compat folder for both servers. In a pinned
vLLM client environment print the 8K C1 command without sending requests.

```bash
python benchmarks/bin/iqr_screen.py --tokenizer /mnt/world7/AI/Models/Qwen4-35B-A3B-Qwen/tokenizer-compat \
  --context 8 --concurrency 1 --out "$W/runs/iq5-c1"
```

Add --identity FILE and --run only for an authorized live endpoint. Supply a
JSON object with runtime, checkpoint, tp, draft, kv, engram and sanitized
launch command. Use a fresh directory each time. The client uses two waves,
fixed seed, warmup and 128 output tokens. Reject mismatched actual lengths.
Check prefix reuse, especially repeated warmups. Submitted concurrency alone
does not establish active concurrency. Use BETTERBENCH_PROFILE=iqr-screen
with benchmarks/bin/run_betterbench.sh for a short workload screen on the
pinned BetterBench checkout. A single run per category cannot estimate tails.

## Stage 1 exit

[CPU receipt](cpu-receipt.json) records the local binary digests, inventory
and selected host checks. The native build finished and rad-info found
646 libr4d kernels for gfx1201 and the Qwen4 architecture. The config check
and PLE inspection passed. A synthetic, network-isolated streaming server
exercised the client with the local tokenizer. No GPU was exposed. The next
action after assignment is a TP1 native IQ5R startup and short generation
before timing. The model server, actual KV allocation, speculative acceptance
and hardware kernel selection have not been tested.

## TP1 routed method preview

The explicit IQ5RLayerConfig targets just one vLLM 0.35 RoutedExperts
instance. No registry or production defaults change. Load from the pinned
StillDeadcode source above, using its independently built libr4d and the
host oracle. Build the additional thin ABI adapter on the host.

```sh
c++ -std=c++20 -O2 -fPIC -shared -I"$root/abi" routed.cpp -o "$W/routed.so"
```

In radiance-helper:pr52-9648aa9d mount the reference build at /build,
the authenticated IQ5R folder at /models, this directory at /preview,
and the adapter and host oracle at /routed.so and /oracle.so. All mounts
are read-only. Restrict the container to the assigned render node and
/dev/kfd, pin ROCR_VISIBLE_DEVICES to that device UUID, set HOME=/tmp,
disable networking and use python /preview/check_routed.py.

The method uses the v2.11 ABI in abi/rad_abi.h with
libr4d/r4d_quant_act_fp8.hip and libr4d/r4d_moe_iqr.hip. Keep packed
storage and graph owners alive together on the loading device. The
current method requires external routing and separate shared experts.
It handles at most 8192 top-eight tokens. This test exercises real
RoutedExperts.forward_modular, without the full model or serving router.
Layer 22 has four BF16 exceptions. The initial implementation computes
all four every time, even without hits. The timing-only control omits
that work strictly when the fixture excludes those IDs. Never use the
control as a serving shortcut. The 3% relative L2 check is a gross
layout smoke against FP32 without activation quantization, not a quality
or model acceptance threshold.

The current opt-in preview uses protected.py to replace only the selected
BF16 rows after each packed projection. It reads the live offsets, so the
graph may replay with changed expert IDs. It still pays for placeholder
IQ5R math on these slots. Setting packed.sparse=False before capture
retains the dense BF16 comparator. The two use different accumulation
paths. Compare the recorded error as well as the timing before adoption.

[Paired receipts](../../benchmarks/results/20261219-helper-tp1/routed-paired.txt)

## Trunk, output head and shared expert

Build the combined adapter instead of the routed-only object to run
check_dense.py and check_block.py under the same mounts and GPU lease.

```sh
c++ -std=c++20 -O2 -fPIC -shared -I"$root/abi" dense.cpp routed.cpp -o "$W/combined.so"
# Bind combined.so at /routed.so in the check container.
```

Dense reads encoding 6 (FWHT128) and 5 (unrotated head) from the pinned
index. Both have INT8 codes with one BF16 scale per row per 128 columns.
The native layout hook checks that descriptor and produces fragment-order
weights. Use the corresponding activation quantizer followed by the
libr4d M16 path through M=64 or the tiled path above that. Limit the head
to selected positions, since the output buffer is proportional to M × N.

[Hardware spot checks](../../benchmarks/results/20261219-helper-tp1/dense.txt)
cover nine matrices at M=1,8,65,128. Compare columns 0,15,16,N/2,N-1
against CPU groupwise dots using unnormalised FWHT for encoding 6 only.
The maximum relative L2 across these slices was 0.283%. This checks
matrix arithmetic, not projection splitting, head order or model output.

The [MLP screen](../../benchmarks/results/20261219-helper-tp1/mlp.txt)
runs the layer 22 checkpoint gate, vLLM FusedTopKRouter and RoutedExperts,
then the rotated shared expert and BF16 sigmoid gate. Two changed BF16
activation batches per shape matched eager exactly on graph replay.
Times are means of 20 replays in microseconds (excluding HC and attention).
This explicit assembly does not register a full Qwen4 model. Verify
the deployed GateLinear dtype, router padding, GDN and QSA packing,
PLE table routing and draft feature taps before a serving claim.

### TP1 projection packing

Use the dense check container with the original Qwen4-35B-A3B-Qwen
safetensors mounted read-only at /hf and run python /preview/check_projections.py.
The [receipt](../../benchmarks/results/20261219-helper-tp1/projections.txt)
checks the original BF16 A and B against the reordered RAD pair in every
GDN layer and checks the BF16 QSA index projection at every attention layer.
vLLM 0.35 expects B followed by A. Keep QKVZ in place. Join gated Q,
K and V before native fragment packing to share activation quantization.
The layer 1 and 3 random-input comparison to HF FP32 projection arithmetic
measured 0.97–1.02% relative L2 across five outputs.

Layer 3 graph replay fell from 56.03 to 39.18 µs at M1 and 274.76 to
216.42 µs at M1024 against separate INT8 projections plus concatenation.
GPU events bracket 50 calls after five warmups. All five sizes matched
the separate path exactly, including graph replay after input replacement.
Keep the joined form for TP1 experiments. This excludes attention itself,
model loading, TP sharding and serving. No production route changed.

### TP1 disk-backed Engram handoff

Use the same preview container as check_block.py with the scoped io_uring
seccomp profile from the TP1 screening and run python /preview/check_ple.py.
The RAD table is a single FP8 E4M3FN shard of 160003584 rows by 128 bytes
at offset 82186240. Bind its private file mapping to the installed vLLM
disk embedding and widen the single BF16 scale exactly to float32.
The existing disk reader takes ownership of its own descriptors. No
extracted file or full-table RAM allocation is needed.

The [GPU 1 receipt](../../benchmarks/results/20261219-helper-tp1/ple.txt)
compares 16 IDs including duplicate, page-boundary and end-of-table cases
against independent file reads. Buffered and explicit io_uring each matched
the raw bytes and all 2048 BF16 values after device dequantization.
This fixture initializes only the disk reader fields, bypassing distributed
initialization. Full model loading, live n-gram IDs, scheduling and graph
staging remain to be checked. Use bind_ple only with the authenticated
IQ5R index and an empty FP8 disk layer before model state initialization.

### TP1 host packing

Run python /preview/check_pack.py without GPU devices. Bind the pinned
checkpoint directory at /models and the host bridge at /oracle.so as
above. Set PyTorch CPU threads to one to avoid nested parallelism.
The [CPU comparison](../../benchmarks/results/20261219-helper-tp1/pack.txt)
covers both layer 22 banks in expert order, including protected BF16
entries, all packed bytes and scale buffers. Eight independent file
positions reduced the combined pack time from 13.118 to 1.661 seconds
in one serial-then-parallel observation. File cache state can affect
timings. This excludes stacking, GPU copies and inference. The default
remains serial for individual diagnostic calls.

### Experimental vLLM target smoke

Use the check_ple.py container plus 4 GiB shared memory and the original
Qwen4-35B-A3B-Qwen directory at /model:ro for metadata and tokenizer.
Use a writable private AITER cache. Set HF_HUB_OFFLINE=1,
VLLM_ENABLE_V1_MULTIPROCESSING=0, VLLM_ROCM_USE_AITER=1 and IQR_TRACE=1.
Run python /preview/check_model.py. Run python /preview/check_padding.py
in the same image without devices for the mixed-row regression.

The opt-in iq5r_preview loader is restricted to an isolated single-process
experiment. During construction it temporarily substitutes Identity for
stock MoE allocation. After restoring the constructor it fills all 40
layers with packed blocks. Never use this hook in a shared interpreter.
Only text-only TP1 eager target inference with the pinned file is tested.
No bundled draft, graph compilation, distributed expert metadata, reload
or service support is implied.

The first mapping attempt double-mapped in_proj_ba. Supply separate B and A
to vLLM's own mapper. A later warmup exited 139 with an HSA exception.
Serialized diagnostics caught all minus-one expert IDs for a two-row
warmup at layer zero before scatter. vLLM uses that sentinel for padding.
Mask only declared padding before indexing and zero its routed result.
The [guarded rerun](../../benchmarks/results/20261219-helper-tp1/loader.txt)
loaded all layers and generated 16 tokens on GPU 1 with direct FP8 Engram.
The 22.98 GiB model measurement excludes the 1.5 GiB KV budget and other
runtime allocations. Per-layer synchronization invalidates throughput
comparisons. This single prompt establishes execution only.

### Reproducing the integrated TP1 screen

The [workstation launcher](run-tp1.sh) uses the exact control image ID,
GPU 1 lock, PCI address, ROCr UUID, and previously generated scoped
seccomp profile at $W/tp1/ring.json. Check current authorization and
resource availability before use. It expects the host bridge and combined
adapter built above, the World7 originals, and private tp1/cache/aiter
and tp1/iqcache directories. No network or service listener is needed.
From the repository root use bash upstream/iqr-preview/run-tp1.sh with
arguments panel 3, panel 7, capacity 3, long 3, prefill 3 2048 or
prefill 3 4096. Save IQRESULT and IQCHAT lines to World7. The long run
uses automatic context sizing. The launcher never selects a second GPU.

### Isolating the RDNA4 HyperConnection kernels

For the two-site test use the combined preview image with the same GPU 1
device lock, UUID and model mounts as run-tp1.sh. Invoke python
/preview/check_hc.py. It initializes a single-rank process group, toggles
the module's row threshold, checks counter reset and verifies M33 fallback.

For the integrated panel extract only hyperconnection.py and
ops/hc_rdna4.py from /opt/vllm/lib/python3.12/site-packages/vllm/models/qwen4_exp/amd
inside radiance-helper:preview-035-four. Bind each read-only to the
identical path in the control container for run-tp1.sh panel 7. File
SHA-256 values in that order are
87403525985e06061268618e46dca38ac21b40bdd8fbb9647ea53165d6ad6ec9 and
c1d34bde2ecc177a1ce17aa04695abfbb0512bdf7d2de8121f45cefc5f4d389d.
Keep the other preview files out of this comparison. See the
[results and limitations](../../benchmarks/results/20261219-helper-tp1/README.md#rdna4-hyperconnection-screen-pr-74287).

### GDN scan-only comparison

Run the two images sequentially after confirming GPU 1 availability.
The launcher also accepts hc for the combined-image isolated HC test.

```bash
D=upstream/iqr-preview
bash "$D/run-tp1.sh" scan-control > "$W/tp1/scan-control.log"
bash "$D/run-tp1.sh" scan-211 > "$W/tp1/scan-211.log"
python3 "$D/check_scan_pair.py" "$W/tp1/scan-control.log" "$W/tp1/scan-211.log"
```

The seeded single-sequence fixture uses 16 key heads and 32 value heads,
normalized BF16 Q/K, KKT solve, chunk-local cumulative gates and nonzero
FP32 state. It checks eager vs graph output and final state. GPU events
time only the scan with three groups of 40 graph replays per length.
The reader rejects mismatched operands, kernel entry point, output or
state before comparing medians. This does not measure full prefill or
validate all recurrence paths.

### Matched TP1 controls

With the same GPU 1 authorization and prerequisites as run-tp1.sh,
`IQR_QUARK=1 bash run-tp1.sh panel 7` switches to the unmodified AMD
checkpoint and native Quark W4A16. Compare with `bash run-tp1.sh panel 7`.
Each uses its own original Engram precision. These are whole-model
performance controls, including differences in draft acceptance.

To isolate #74920 from the four-change preview, stage just the four
Python files from the pinned image. From this directory run

```bash
set -e
run=/mnt/world7/Scratch/radiance-helper-v035-01/tp1
cid=$(docker create --network none --entrypoint /bin/true sha256:1e00c0ee0415078424bb11b0cd8eff69be6910ddd0aae58d14348e3e2497d4f4)
trap 'docker rm "$cid" >/dev/null' EXIT
for f in $(awk '/^\+\+\+ b\//{print substr($2,3)}' 74920.patch); do
    mkdir -p "$run/qsa/$(dirname "$f")"
    docker cp "$cid:/opt/vllm/lib/python3.12/site-packages/$f" "$run/qsa/$f"
done
IQR_KV=auto bash run-tp1.sh prefill 3 2048
IQR_KV=auto IQR_QSA=1 bash run-tp1.sh prefill 3 2048
```

The unchanged FP8 control omits both environment variables.

### Stage 2B screening commands

From this directory, use the same pinned image, draft and GPU 1
checks as above. The [measurements](../../benchmarks/results/20261220-helper-iq5r/README.md)
separate cold, cached, and distinct agent histories. For the HC switch
copy hyperconnection.py and ops/hc_rdna4.py from the preview image's
vllm/models/qwen4_exp/amd/ tree to the matching paths under
`$W/tp1/hc74287/`. The launcher verifies hashes before running.

```bash
bash run-tp1.sh agents 3 2048
bash run-tp1.sh shared 3 2048
bash run-tp1.sh periodic 3 2048
IQR_MORE_KV=1 bash run-tp1.sh periodic 3 2048
IQR_HC=1 bash run-tp1.sh service 7
IQR_HC=1 IQR_FP8_DRAFT=1 bash run-tp1.sh work 7
```

Work uses the v0.35 in-process chat renderer and cumulative engine
outputs. The timing pass instruments up to 256 calls per boundary
with paired HIP events. Target replay excludes logit sampling. Draft
replay is nested inside the proposal interval. Never sum them.
The counters include stream gaps and the event pass has instrumentation
overhead. The other prompts run without events. Delivery gaps refer to
engine chunks (possibly multiple tokens). GPU samples are coarse and
World7 NVMe counters include other activity on that device.
Service adds repeated C# context, schema-constrained output and a
local parsed tool fixture. No external tool is invoked.

For the optional expert transport screen, compile the small host adapter
against the same pinned 127f1647 source as the original paired tests.

```bash
test "$(git -C "$W/sd211" rev-parse HEAD)" = 127f164786e107d2c93c7021d9711db1c06a4a43
TMPDIR="$W/tp1" c++ -std=c++20 -O2 -fPIC -shared -I"$W/sd211/abi" transport.cpp -o "$W/tp1/transport.so"
bash run-tp1.sh transport
```

IQR_TRANSPORT defaults to torch. The experimental scatter option uses
libr4d r4d_rad_moe_scatter_inv for both offsets and inverse permutation.
The both option also uses r4d_rad_moe_gather_inv in place of the PyTorch
scatter-back and weighted reduction. Both are limited to TP1 top-eight
routing over 256 local experts. The native gather can change reduction
order. Check the isolated paired results before use.

Run `IQR_MORE_KV=1 IQR_HC=1 bash run-tp1.sh service 3 2048`
for the short workload with additional cache. The larger allocation
requires 31 GiB free before launch and is restricted to width three.
The optional `aligned 3 2048` mode primes only the shared 112,000
prompt tokens before generating 512, then submits the same 128,000
token branches as `shared`. It does not change retention policy.

For the five-branch boundary test set IQR_MORE_KV=1 and use
`bash run-tp1.sh five 3 2048`. This uses the same common-only
priming protocol as aligned, with five new private suffixes.
See the [profiles](../../benchmarks/results/20261220-helper-iq5r/profiles.json)
and [measurement notes](../../benchmarks/results/20261220-helper-iq5r/README.md).

### Stage 2C matched width panel

Use `IQR_HC=1 bash run-tp1.sh sweep 3 2048` and substitute 4, 5 or 7.
Start each in a fresh process with no other IQR overrides. The sweep
uses 4 GiB FP8 KV and BF16 drafting. Each coding burst has a short
warm-up at the same concurrency. Check for remaining first-use JIT,
actual cache hits, output lengths and active overlap in the records.
Compare wall rates on uninstrumented waves. Only timed-coding has HIP
event hooks. Width four uses 2240-token blocks for QSA divisibility.

For a width-three concurrency boundary run, use
`IQR_HC=1 IQR_MORE_KV=1 bash run-tp1.sh density 3 2048`.
This sets 262,144 max model length, 4.5 GiB KV, automatic block size
and 16 scheduler slots with graph buckets for 1, 2, 4, 8, 12 and 16.
These are configuration limits. Report actual active decoders, overlap
and waiting from IQWORK. The profile-coding wave isolates the fifth
target replay with torch.profiler after the normal performance waves.
Use IQPROFILE device events for ranking only. Durations can overlap
and profiling changes timing. An empty device event list is inconclusive.

Use `IQR_HC=1 bash run-tp1.sh api 3 2048` for the matched HTTP
comparison with sweep 3. The OpenAI server binds 127.0.0.1 inside a
network-isolated container and exits after local test traffic. No
published ports. IQHTTP rows report submitted concurrency, wall time
and first nonempty content for streamed calls. They cannot establish
active concurrency. Compare the generated digests, actual lengths
and completion reasons before attributing a difference to HTTP.

After checking density headroom, use `IQR_HC=1 IQR_MORE_KV=1 bash run-tp1.sh boundary 3 2048`
for independent three-way 128k requests followed by a common-only
prime and two six-way 128k waves. Use the same engine throughout.
This tests admission beyond the previous operating points. A completed
wave with queueing, eviction or preemption is not a new safe limit.

### Experimental FP8 causal prefill

The local 74920-unit-fp8.patch extends only the pinned #74920 AMD
QSA module. It retains the upstream all-keys test and sparse verification
path. Use BF16 queries and outputs with explicit per-tensor FP8 cache
mode. The same unit-scale requirement as AMD sparse QSA applies.

After staging the #74920 files above, from this directory run:

```bash
set -e
p="$run/qsa/vllm/models/qwen4_exp/amd/qsa.py"
echo "07d3e64cdc472c741c0424b4deb0dc4567722042fdee6fa92f14f4434ec744d5  $p" | sha256sum -c -
mkdir -p "$run/stage2c"
patch --batch --fuzz=0 -o "$run/stage2c/qsa.py" "$p" <74920-unit-fp8.patch
bash run-tp1.sh causal-check
```

The fixture uses reversed physical pages, a prompt straddling two
pages, a rejected non-unit scale, full sparse comparison and three
FP32 focal rows. Require relative L2 below 0.015 in this screening
fixture. This does not establish bitwise or model-level fidelity.
Only after the screen passes, use IQR_QSA=fp8 for paired prefill runs.

The shared gate microbenchmark reuses StillDeadcode 127f1647 INT8
gated GEMM with its Hadamard quantized epilogue. Only the 40 shared
expert pairs use the tested descriptor. No routed IQ5R or protected
BF16 expert is converted. Compare layers 0 and 22 on synthetic BF16
activations, including changed and restored graph inputs. The measured
path excludes the scalar shared gate and final residual sum.

```bash
TMPDIR="$W/tp1" c++ -std=c++20 -O2 -fPIC -shared -I"$W/sd211/abi" shared_gate.cpp -o "$W/tp1/stage2c/shared_gate.so"
bash run-tp1.sh shared-check
```

### Single Stage 2C candidate

From this directory run `bash run-tp1.sh global` in a shell free of
IQR overrides. This is an offline workload, without a listening server.
It selects width three, BF16 DFlash2, fused HC, eight slots, FP8 KV
(4.5 GiB), 2,048 batched tokens, 262,144 maximum total tokens and
periodic prefix state every 34,816 tokens. It checks block size before
submitting requests. Keep the launcher's idle GPU 1 and 31 GiB free
VRAM checks. One engine handles short coding waves, four branches of
a common history and a separate 262,144-token request. IQWORK records
text hashes and IQRESULT records synthetic context measurements.

For independent prefill comparisons run `bash run-tp1.sh prefill 3 2048`
with no overrides, then with only IQR_READER_THREADS=8 or only
IQR_QSA=fp8. The latter prints post-warmup dense call counts by maximum
query length. The reader default remains 16 at queue depth 16.

### Stage 2D recovery

[Evidence and recipe identifiers](../../benchmarks/results/20261220-helper-stage2d/README.md).
Use one command, `bash run-tp1.sh global`, after preparing the same
mounts as Stage 2C and transport.so as in Stage 2B. The experimental
default now uses native stable sorting and a four-lane FP32 inverse
gather for 1–32 rows. All other rows retain torch ordering and gather.
The global workload includes two independent long histories and
returns to short coding requests after the 262,144-token turn.
Use `global-control` to reproduce the original Stage 2C panel and
implementation. The separate `lane4-http` mode runs a loopback HTTP
comparison with the candidate settings, without exposing a host port.
These options do not register a new production default.

Use `gather` for the GPU operation regression after changes to torch,
Triton or libr4d. Any four-lane disagreement fails the check.
The other modes in the report are independent research controls.
The rejected second-graph and marker diagnostics require the exact
runner source from the pinned image. Stage those optional files once
on World7 from this directory, without attaching a device.

```bash
out=/mnt/world7/Scratch/radiance-helper-v035-01/tp1/stage2d
mkdir -p "$out"
image=sha256:45227477f526e555e94bffcaef85ed13ef624dd414d0255da29b9cc8aa7e42ef
docker run --rm --network none --entrypoint cat "$image" \
  /opt/vllm/lib/python3.12/site-packages/vllm/v1/worker/gpu/model_runner.py >"$out/model_runner.py"
docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$out:/out" -v "$PWD:/preview:ro" --entrypoint /opt/rocm/bin/hipcc \
  "$image" --offload-arch=gfx1201 -O2 -shared -fPIC /preview/clock_marks.hip -o /out/clock_marks.so
```

### Stage 2E · Expert RAM placement on GPU 1

Follow the Stage 2D setup including transport.so. The [placement
plan](../../benchmarks/results/20261220-helper-stage2e/plan.json)
is tracked. Mounts remain offline and internal to the launcher.
Do not combine these commands with preview overrides. Start with
the fixture for changes to the kernel ABI or packed weight layout.

```bash
D=upstream/iqr-preview
python3 -m unittest discover -s "$D" -p test_heat.py
bash "$D/run-tp1.sh" move-check
bash "$D/run-tp1.sh" ram-global
bash "$D/run-tp1.sh" ram-http
```

Each command is independent. The hardware checks require a free
workstation GPU 1 and the established dedicated lease. The RAM
launcher checks available host memory and pressure before startup.
Keep at least 32 GiB available for these tests. The HTTP check
runs in the isolated container and shuts down on completion.

Use `ram-global` for the offline 16-slot performance candidate.
Use `ram-history` only for longer generated outputs and the target
wait discriminator. Restore the previous resident setup with
`global` or `lane4-http`. No model file is rewritten, and no change
persists across containers. `ram-prefill` is the separate 4,096-token
batch experiment. See [benchmarks](../../benchmarks/results/20261220-helper-stage2e/README.md)
for exact revisions, controls, limitations and cold-tier sizes.

Cold rows keep their original packed weights on pinned host memory.
Their scales stay in VRAM. The GPU reads them via vLLM's mapped
tensor view and follows the same pointer tables during graph replay.
A decaying activity score may replace one inactive slot per layer
per small forward. Backup rows in host memory keep evicted experts
readable. This design assumes one sequential target worker stream,
the verified 40-layer format and the tested R9700. Do not apply it
to parallel workers, different shapes or released configurations
without checking their ownership and layout.

## TP2 research handoff on ai-deploy

[Stage 3](../../benchmarks/results/20261220-helper-stage3/README.md)
documents the separate TP2 rank layout, pack cache and graph checks.
Use stage3_config.configure followed by variants.experiment from that
directory with the control preset. Each rank owns its own planes, headers,
scratch and graph pointers. The saved JSON includes effective arguments.
Keep the stock image and release path independent. The RAM presets are
experimental. Do not use Quark grouped prefetch on the screened setup.
