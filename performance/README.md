# Radiance performance profiles

[Standalone 2.14 measurements and caveats](../upstream/standalone-214/GPU.md) cover the opt-in ABI 54 resolver. The previous [Standalone 2.13 upgrade and CPU checks](../upstream/standalone-213/README.md) keep these 2.11 receipts as controls.

**Porting or tuning?** The resolver targets R9700 (gfx1201). On another GPU start with the [performance playbook](../docs/performance/OPTIMIZATION_PLAYBOOK.md) and [validation workflow](../docs/maintenance/VALIDATION_WORKFLOW.md). For Nanbeige IQ8R concurrent text with DFlash2, the opt-in [throughput variant](../docs/../upstream/nanbeige43/PERFORMANCE.md) has separate measurements from the registry default and the LoRA recipe.

[Getting started](../docs/getting-started.md) explains which engine to build and how to go from a profile to a running server.

The [repository guide](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/main/performance/README.md) is canonical for links and updates. Use the [registry](registry.yaml) to resolve a research profile for the hardware in front of you. No server starts during resolution. Existing Docker, Kubernetes and production defaults are unchanged. See the [optimization catalog](../docs/diagnostics/RADIANCE_PERFORMANCE_CATALOG.md) for earlier experiments.

## First run

Run from the repository root with Python and PyYAML on the inference host.

```sh
python tools/radiance.py profile --list
python tools/radiance.py profile --model muse-iq8r
python tools/radiance.py profile --model qwen4-iq5r --engine v035
python tools/radiance.py profile --model muse-iq8r --pci 0000:06:00.0
python tools/radiance.py profile --model muse-iq8r --set max-model-len=128000
```

Replace the example PCI address with the one assigned to you. With no selection the resolver considers all supported physical cards visible in sysfs, regardless of process visibility masks. It joins KFD gfx1201 nodes to DRM render devices by PCI address, checks vendor/device and total VRAM and host memory, and reports free memory and link data. This cannot establish ownership, available peer access or an allocation budget. Acquire the site lease and check current load, memory pressure, model hashes, container mounts, image and rollback before any launch.

A registered ID declares the intended model. For automatic identification, supply a .rad path (full SHA-256 read, potentially expensive) or a Hugging Face directory (config.json fingerprint only). A config match cannot authenticate weights. Verify the exact staged revision separately. Unknown content or unsupported topology yields fallback with no settings. Missing paths and contradictory explicit requests are errors.

Read the JSON before rendering. Use observations for scheduling. Match the exact engine, TP, prompt and generation budget or named workload, and separate primed reuse from cold prompts. Missing values are unknown. Compare p95_ttft_s to your first-token budget before using peak_active as a planning point. For example, eight IQ5R requests with 126,976 input and 1,024 output each reached eight active, with p95 TTFT of 308 seconds. A low-latency queue should avoid that combination. The observations disappear after overrides. A scheduler should distinguish these states.

| Status | Action |
| --- | --- |
| fallback | Preserve existing runtime settings. Do not schedule a tuned profile. |
| reference | Consult the named launcher. No automatic render. |
| experimental | Check selected rules, rejection reasons, evidence and memory constraints before an isolated test. |
| unmeasured | A user override invalidated measurements. Benchmark before using the new limits. |

Hardware settings are overlaid by family, measured model/TP and explicit overrides in that order. Sources record the winner for each setting. Only the three Muse ceilings for context, sequences and prefill may be reduced. The exact Flash reference is read as a unit. No model inherits an optimization from a capability alone.

## Choose a workload

* **Muse IQ8R TP2** is the mixed-agent preference. Use exact TP transport, INT8 KV, 32 slots, 1,024 prefill tokens and auto:0.25 interleave. Draft width 15 shortens at three decoding sequences and stays short until one remains. In the [combined comparison](../benchmarks/results/20261220-helper-muse/combined.json), median solo wall output rose from 106.5 to 189.3 tokens/s. C32 fell from 1,138 to 1,111 aggregate tokens/s. Keep fixed three for a consistently saturated queue. The 464 tokens/s result used 16 primed 128K requests. Do not advertise 16 simultaneous cold 128K requests. Keep tool calls supervised.
* **Muse IQ4R** has independent receipts. Consult [Muse scheduling](../docs/diagnostics/MUSE_SCHEDULING.md) and [capacity](../docs/diagnostics/MUSE_GLIMMER_PERFORMANCE.md) for TP1, repeats, vision and duplicate tool limitations. Neither configuration proves token parity with another width.
* **Qwen4 IQ5R and AMD Quark MXFP4 TP2** use separate vLLM 0.35 overlays with FP8 KV, fixed three, direct Engram and the measured collective path. Native W4A16 belongs to Quark. IQ5R has 24 configured slots, MXFP4 has 16. Read the [Stage 3 envelope](../benchmarks/results/20261220-helper-stage3/README.md) before scheduling. The 262,144 limit is per sequence including output. It cannot be multiplied by slots. Use measured active counts for the matching length and cache state, reserve output, and queue excess work. Missing measurements mean unknown capacity.
* **Qwen3.8 Flash** uses a separate tiered expert experiment with lossy transport. Preserve the mounted build and writable /stats requirement. Qwen4 FP8, Qwen3.8 FP8 and IQ5R TP1 point to their existing references. Never assume a dense Muse setting transfers to MoE.

## Render explicitly

```sh
python tools/radiance.py profile --model muse-iq8r --experimental --format yaml > muse.yaml
python tools/radiance.py profile --model qwen4-iq5r --experimental --format compose \
  --template "$RC1_JSON" --models "$MODEL_ROOT" --scratch "$SCRATCH" > candidate.json
docker compose -f candidate.json config -q
```

Use a private working directory outside Git. Muse YAML expects the recorded /models/muse.rad inside the pinned standalone container. Its internal listener binds all interfaces, so publish to loopback only. Qwen4 expects a trusted, resolved single-service [RC1](../docs/numerical-assurance/IE027_RC1.md) JSON template with the original devices, model and draft mounts and loopback binding. Keep site-specific paths local. The adapter reuses [Stage 3](../upstream/iqr-preview/stage3_config.py) and checks the final command, image and recorded flags. A renderer does not validate arbitrary host mounts or authorize launch.

## Compare bounded candidates

```sh
python tools/radiance.py optimize --model muse-iq8r
python tools/radiance.py optimize --model muse-iq8r --tasks c32-512 --save busy.json
```

For IQ4R, TP2 uses C8/C16/C32 from scale.json and TP1 compares solo/C4/C8 widths. Lossy transport is excluded. IQ8R TP1 rejects both historical controls due to tool failures. Keep that profile for supervised experiments only.

The default offline comparison uses the two combined IQ8R TP2 arms. It ranks the geometric mean of the median wall output rates for solo, C32 and primed 128K C16. Use --max-p95 in seconds for a TTFT ceiling per wave. Missing waves, invalid completions, preemptions or explicit functional failures disqualify an arm. Historical arms may lack functional checks. Scores cannot establish quality or production readiness. Use --receipt with a matched run for other Muse targets. The IQ4R TP2 C8/C16/C32 panel selects a 4,096-token prefill budget among its eligible exact arms. This does not supersede the later mixed-workload profile. Inspect prompt lengths, caps and cache state before comparing. A single surviving arm gives no comparative recommendation. Saving creates a new file and never changes the registry.

Optional live mode requires a separately provisioned trusted supervisor via --runner /absolute/path --budget 900. Only IQ8R TP2 with two frozen configurations is supported. The supervisor reads one JSON object on stdin with schema, model, revision, image, two configs, tasks and Unix deadline (maximum 3,600 seconds). It must own the lease, enforce deadline and guards, restore service even after interruption and emit only a combined-format receipt to stdout. Report the exact tasks solo, c32-512 and contracts-low per arm, including low-effort inspect_build, find_symbol, get_ticket and read_file checks. Late results are rejected. The client allows 120 seconds for teardown before timeout. The supervisor interface is tested with a mock. No live supervisor is installed by these tools.

## Add or update a profile

1. Check the [maintenance policy](../docs/maintenance/TESTING_POLICY.md) and prior results for the closest architecture. Record model revision, artifact fingerprint, compiler/runtime and topology. Keep a new runtime under a distinct engine key if an older receipt still depends on the previous pin.
2. Add the smallest reusable rule with required capabilities, explicit conflicts, engine and a matched evidence path. Register the model family and opt in per TP only after measurement. Use reference for an existing launcher when no measured adapter exists. Record limitations and failed transfers alongside wins.
3. Prefer a measured configuration over copying flags. For Muse, bind the zero-based arm, revision and topology, and confirm the restored receipt. For a new runtime, implement a narrow renderer in [performance.py](../tools/performance.py) and compare its output to a sanitized receipt. Never put credentials, private Compose files or raw requests here.
4. Extend [CPU tests](../tools/test_performance.py) for positive resolution, mismatched hardware, stale evidence and incompatible rules. Run the following checks. Keep hardware experiments separate from CI.

```sh
python tools/validate_control_plane.py
python tools/radiance.py test pr
```

5. On authorized hardware, run matched warm and fresh requests, record completed and peak active separately, and inspect TTFT, preemptions, restoration and any functional regressions. Refresh the profile, evidence links and catalog together. Preserve the old control for rollback. Follow the [release policy](../docs/maintenance/RELEASE_POLICY.md) before changing any default.

## Qwen4 transfer experiment on dual R9700

Use `python performance/compare.py` for the [control](control.json), [dynamic](dynamic.json), [chunk](chunk.json) and [slots32](slots32.json) receipts. Each keeps exact arguments, the image digest, GDN result, timings, short waves and capacity counters. Each arm ran once on the same host. Short waves repeat in the printed table when the same server ran two capacity waves. Active and queued are independent observed peaks.

To reproduce, render the IQ5R TP2 service above. Use each receipt's command array with that service, the same binaries, device order and existing Stage 3 admission and restoration procedure. Hold 10 GiB of FP8 KV per GPU constant. Verify actual GDN block size, health, smoke and the three prefix-resume cases before timing. Run in a separately authorized isolated window.

```sh
python upstream/iqr-preview/stage3_panel.py 2 8 24 24
python benchmarks/bin/run_serving_capacity.py --model qwen4-dev \
  --input-tokens 7936 --output-tokens 256 --concurrency 8 --request-timeout 460 \
  --salt "$UNIQUE_RUN_ID-cap-8192-8-256" --server-metrics --output wave.json
```

Use a new salt for every wave. Only slots32 adds 1,792 input plus 256 output at C32, with graph sizes 112 and 128 added. Dynamic requests seven proposals for batch sizes one and two, three for sizes three through 24. It also changes graph geometry and the GDN block from 2,176 to 2,304. Configuration alone cannot prove per-step dispatch. Chunk reduces prefill from 6,144 to 4,608. An initial 4,352 attempt (rh3-NXODxshm) stopped before timing because the prefix-resume gate requires two blocks plus 11 tokens. Its endpoint was restored. This is a harness constraint. The experiment does not establish a runtime failure at 4,352.

| IQ5R TP2 | Solo TPS | C24 TPS, two waves | Fresh 8K C8 TPS | C8 p95 TTFT seconds |
| --- | ---: | ---: | ---: | ---: |
| Fixed 3, 24 slots, 6,144 prefill | 84.6 | 625.8 / 666.2 | 117.9 | 13.62 |
| Dynamic 7 to 3 | 94.5 | 498.2 / 514.5 | 117.2 | 13.66 |
| 4,608 prefill | 84.5 | 638.1 / 640.1 | 117.2 | 13.93 |
| 32 slots | 85.1 | 659.8 / 640.6 | 119.2 | 13.58 |

Keep fixed three and 24 slots for the shared IQ5R queue. Dynamic helped the solo prompt and lost about 22% of mean C24 throughput. The smaller chunk showed no clear benefit. The 32-slot run reached 32 active and 452.2 aggregate TPS on a single fresh 2K wave with p95 first token of 12.1 seconds. That is a useful capacity lead for short jobs. It does not establish sustained C32 or any long-context uplift. The small C8 differences are within a range where repeatability is unknown. These figures measure output tokens per wall second including prefill. No broader numerical or release qualification is implied.

## Muse INT4 Efficient on dual R9700

Historical files only. For the new models use [IQR V4](#refreshed-muse-iqr-v4).

Use the standalone experimental resolver. The file selects the draft precision.
No automatic download, conversion, server restart or change to production occurs.

| Named preview | Measured file | Preferred plugin | Compatible fallback |
|---|---|---|---|
| muse-int4-efficient | mix-efficient-df.rad | shared.so | original.so |
| muse-int4-efficient-fp8 | fp8.rad | combined.so | native3.so |

Start with the original mixed-bit draft for interactive use. Select the FP8
file explicitly for the high-concurrency trial. See the [measurements and
limitations](../docs/diagnostics/MUSE_DFLASH2.md). Both use the grouped
kernel, exact TP2, i8 KV, 4096-token budget, 32 slots, 131072 context,
2048 MiB prefix cache and 16 checkpoints. DFlash2 shortens from 15 proposals
to three at three active decodes. These are text research profiles. Context
and sequence limits are independent and do not guarantee combined capacity.

Point ASSETS at a directory of files or symlinks with the plugin names above,
grouped.so and muse-false.jinja. original.so is the !118 Builder architecture.
native3.so is the separate-gate FP8 build. The other names correspond to
[these build modes](../upstream/muse-meta/spec/README.md). Only measured
binary digests in registry.yaml are eligible. Treat a rebuilt binary with a
new digest as a new candidate. Preserve old evidence when adding a route.

```sh
python tools/radiance.py profile --model muse-int4-efficient
python tools/radiance.py profile --model "$RAD" --assets "$ASSETS"
python tools/radiance.py profile --model "$RAD" --assets "$ASSETS" --experimental --format bundle
```

The first command previews settings. Rendering requires the actual model file,
both cards, verified assets and explicit experimental opt-in. The bundle
provides a pinned image, native config and read-only mounts for an isolated
launcher. Supply the config to the server separately. YAML alone omits mounts.
Check the GPU lease, device mapping and available memory before launch.
Automatic selection uses the first verified architecture in registry order.
For explicit rollback use --route original on the mixed-bit file or
--route native3 on FP8. An explicit route never silently substitutes another.
Missing required files leave the plan without mounts and block rendering.
The existing IQ8R live tuner remains separate. Use spec/summary.py under
upstream/muse-meta for the Efficient campaign's offline comparisons.

### Explicit Muse Efficient specializations

Use the same experimental bundle command with the mixed-bit INT4 file.
The measured [flagship panel](../docs/diagnostics/MUSE_FLAGSHIP.md)
covers these choices. The launcher selects one profile at startup. The explicit auto route adjusts proposal counts inside that server.
The short block includes its anchor. The plugin names count rows.

| Choice | Architecture file | Proposal policy | Useful starting point |
|---|---|---|---|
| automatic | shared.so | 15, then 3 from three active | Mixed traffic and short chats |
| --route short8 | short8.so | 15, then 7 from three active | Four concurrent decodes |
| --route short2 | short2.so | 15, then 1 from three active | Sustained 32-way fixed-length generation |
| --route long | short8.so | 7 from one active | Single 64K–128K generation |
| --route auto | auto.so + muse-auto-core | 15, 7, 3 or 1 based on live load and context | Experimental mixed loads and long solo requests |

For **--route auto** use the [adaptive build and measurements](../docs/diagnostics/MUSE_SCHEDULER.md).
Put both pinned files in ASSETS. Pass the bundle's environment to the
isolated container alongside the usual device and IPC settings. Never inject
MUSE_TRIAL_FEEDBACK into this profile. It is a separate diagnostic.
Omit --route to return to ordinary selection with the original executable.
The name auto refers to live scheduling and requires explicit opt-in.

Build short2 or short8 with [spec/build.sh](../upstream/muse-meta/spec/README.md)
and name the resulting museglimmer.so accordingly in ASSETS. No additional
weight file is needed. These routes require explicit selection even when the
plugin is present. Removing shared.so never silently enables a specialized
block. Keep combined.so exclusive to the separate FP8 draft file. When
extending this table, record a successful restored lane, the binary digest,
the observed block size and threshold, and test compatibility and fallback.

### Single-card Efficient

Use [the TP1 measurements](../docs/diagnostics/MUSE_SINGLE_GPU.md).
Select one PCI address on a dual-card machine. The launcher must expose
only that card's render node plus /dev/kfd, so the chosen card is visible
as device 0. Apply the returned environment and mounts. This is a plan
and does not take a lease or start a server.

```sh
Q=upstream/muse-meta/spec
"$Q/auto/build.sh" "$SOURCE" "$BUILDER" "$NEW" "$CMAKE_PACKAGE"
cp "$NEW/muse-auto-core" "$ASSETS/"
for mode in shared auto short8 combined; do
  "$Q/build-solo.sh" "$BUILDER" "$SOURCE" "$mode" "$WORK/solo-$mode"
  cp "$WORK/solo-$mode/solo-$mode.so" "$ASSETS/"
done
python tools/radiance.py profile --pci 0000:03:00.0 --model "$RAD" --assets "$ASSETS" \
  --route auto --experimental --format bundle
```

Keep the existing grouped.so and muse-false.jinja. SOURCE is the pristine
standalone source. The pinned core is common to the four TP1 measurements.
Mixed-bit defaults to shared (solo-shared.so). Explicit auto (solo-auto.so)
changes proposal count live. Explicit long (solo-short8.so) always uses
seven proposals. For the FP8 file omit --route and use solo-combined.so.
The resolver requires the measured single-rank plugin even if TP2 binaries
are installed. The public image alone cannot run these files.

### Nanbeige4.3 3B on one R9700

Use `--model nanbeige43-bf16`, `nanbeige43-fp8` or `nanbeige43-iq8r` with one explicit PCI address. These return reference configurations because they need private plugin mounts. Use the [bundle and plugin verifier](../upstream/nanbeige43/README.md) to select target-only or DFlash2. The [matched results](../upstream/nanbeige43/results.csv) use INT8 KV throughout. Greedy decoding can vary with batch geometry.

For one R9700 with IQ8R and no adapters, the explicit [throughput profile](../upstream/nanbeige43/PERFORMANCE.md) raises the prefill budget to 8192 and admission to 64. Use the verifier for this opt-in configuration.

For [step-51 LoRA hot loading](../upstream/nanbeige43/LORA.md), select the dedicated `lora` variant through the verifier. It uses one rank-8 slot and turns speculation off. The registry continues to point to the DFlash2 research profiles for plain inference.


## Standalone 2.14 on one or two R9700s

Request the separate engine explicitly. The named model gives a plan only.
The registry's earlier engine and routes remain available unchanged. Use the original Efficient DF file for the text profile. The two registered
[vision profiles](../upstream/standalone-214/STARTUP.md) select disk placement
with a five-minute hold. They require local NVMe for the intended latency.
FP8 draft derivatives remain separate.

```bash
python3 tools/radiance.py profile --engine standalone214 --model muse-int4-efficient
python3 tools/radiance.py profile --engine standalone214 --model "$MODEL" \
    --assets "$KIT" --experimental --format bundle
```

With both cards detected this selects TP2. To request TP1 on a particular GPU
add --pci with the full PCI address. The plan uses hardware UUIDs for ROCr.
The ["auto" route](../upstream/standalone-214/profile.json) keeps the shared head
and controls verification width privately even though native draft-depth is fixed.
No command starts a service or reserves hardware.

Use the [build procedure](../upstream/standalone-214/README.md). Arrange the
measured inputs under KIT as hip/bin/radiance, hip/radiance_home (including both
architecture DSOs, both kernel databases and the runtime kernel libraries),
live/auto.so, live/grouped.so, muse-false.jinja and libomp.so. The resolver
checks hashes before rendering. A different compiler or rebuild can produce
different hashes. Record a new qualification instead of editing the pins in place.
Keep the entire ABI 54 home isolated from the older runtime image. Mount the home
first, then the two private plugins over it. For read-only parents, precreate the
empty kernels/museqad.so mount target. Set RAD_TRIAL_KEY privately at runtime,
use the rendered device and environment fields, and supply the rendered config
to the mounted executable. Keep loopback authentication and validate the
resulting model list and completions before routing traffic. The registry image
identifies the runtime shell only. Running it without the overlays does not run 2.14.


## Refreshed Muse IQR V4

Use the standalone 2.14 asset layout above. For refreshed IQ4R V4 the
resolver selects the [concurrency kit](../upstream/standalone-214/CONCURRENCY.md)
and checks the four replacement pins in concurrency.json. Keep separate TP1
and TP2 directories. The original speed binaries fail this check.
Other tiers still use the historical performance assets. Paths are hashed
before selection. A profile name previews the plan without granting launch.
Do not rename a historical file to select a profile. To see the registered
hashes use `python3 tools/performance.py --list` under `standalone214_vision`.

```sh
python3 tools/performance.py --model muse-int4-iq4r-v4
python3 tools/performance.py --model "$RAD" --assets "$ASSETS" --experimental --format bundle
python3 tools/performance.py --model "$RAD" --assets "$ASSETS" --experimental --format bundle --set mm-max-patches=0
```

For refreshed IQ4R V4 on two R9700s with 32 GiB available RAM, both
commands select the [returning core](../upstream/standalone-214/WARM.md)
by default. Supply the matching binary from returning.json or the dedicated
[G32 bundle](../upstream/standalone-214/g32/README.md). Use a 40 GiB
container, 32 shared slots, 262144 tokens per request and a 12 GiB RAM
prefix cache. The first bundle reads the tower from local NVMe and the
second disables vision. Use `--route cold` with the concurrency binary
for one-shot prompts. A pin mismatch stops bundle generation.

The resolver previews G32 by default on eligible TP2 hardware for the [screened files](../upstream/standalone-214/g32/LOCKIN.md). Rendering requires the matching G32 assets and an exact model digest. Use `--route int8` or `--route bf16` for controls on this build. The original bundle remains INT8. Use `--route g32` to
require the dedicated build or `--route returning` to force INT8 on either
returning build. Use a clean process environment and `--format bundle`.
The YAML field i8 describes the sliding cache. Only the G32 bundle also
sets `RAD_MUSE_GLOBAL_KV=g32`. At startup verify 32.50 KiB global
and 158.44 KiB sliding pages per rank. Active KV streaming remains off.
Never use this single-model resolver as a fleet-wide model identity check.

With the standard core the first bundle enables four slots and reads the tower from
local NVMe on demand. Keep its environment to retain the tower for five
minutes. The second uses 32 text slots, a 131072 context cap and no tower.
Context limits are per request, subject to the shared KV budget. The same
file contains its own drafter. Do not combine a placement override with
the text setting. For one GPU on a dual host specify one `--pci` address.

See the [exact release measurements](../benchmarks/results/20261229-muse-iqr-v4/README.md).
Only standard text bundles show the short text observations.
See [matched numerical and performance results](../benchmarks/results/20261229-iq4r-concurrency/README.md).
Anchored full attention keeps KV boundaries stable across draft widths.
Replay checks apply only to refreshed IQ4R. Keep the same build, TP and context cap for
reproducibility. Other models and sampled decoding are outside this check.

### Muse dual-model fleet on two R9700s

The verified IQ4R V4 and refreshed Trial 535 Vision pair has a separate
[native fleet profile](../upstream/standalone-214/g32/TP2.md). Run
`python3 upstream/standalone-214/g32/fleet_profile.py /path/to/native`
before launch to verify the pinned files and preview its environment.
The ordinary one-model bundle does not enable this fleet-only extension.
