# Choose an engine and run a measured profile

**Porting or tuning?** The resolver targets R9700 (gfx1201). On another GPU start with the [performance playbook](performance/OPTIMIZATION_PLAYBOOK.md) and [validation workflow](maintenance/VALIDATION_WORKFLOW.md). For Nanbeige IQ8R concurrent text with DFlash2, the opt-in [throughput variant](../upstream/nanbeige43/PERFORMANCE.md) has separate measurements from the registry default and the LoRA recipe.

Start with the model artifact and the benchmark you want to reproduce. This repository ships a vLLM distribution and also maintains recipes, patches, plugins and measured configurations for a separate executable called standalone Radiance. A profile records settings for a particular engine and workload. It does not install either engine.

## Which path should I use?

| What you have | Engine and first step | What to supply |
|---|---|---|
| Supported native FP8 or Quark checkpoint for the standard server | **vLLM** · [Compose quick start](../README.md#quick-start) | Model directory, matching weight format and GPU allocation |
| Qwen4 IQ5R transfer experiment | **vLLM 0.35** · [TP2 recipe](../performance/README.md#qwen4-transfer-experiment-on-dual-r9700) | Recorded image, resolved RC1 template, matching model and drafter mounts |
| Muse IQ4R or IQ8R RAD2 | **Standalone** · [Choose a workload](../performance/README.md#choose-a-workload) | Matching .rad file, engine image and topology |
| Muse INT4 Efficient RAD2 | **Standalone** · [one card](../performance/README.md#single-card-efficient) or [two cards](../performance/README.md#muse-int4-efficient-on-dual-r9700) | Packed vocabulary support, matching plugin and assistant variant |
| Nanbeige4.3 3B BF16, FP8 or IQ8R RAD2 | **Standalone** · [conversion and plugins](../upstream/nanbeige43/README.md) | One R9700, verified bundle, architecture plugin and profile |
| Nanbeige step-51 adapter | **Standalone** · [dynamic LoRA](../upstream/nanbeige43/LORA.md) | Patched executable, verified adapter, private endpoint and dedicated LoRA profile |

IQ8R describes a weight format. FP8 weights, FP8 KV storage and an FP8 draft model are three independent choices. Check each one in the measured recipe. TP1 uses one GPU. TP2 shards one model across two GPUs.

## Inspect before launching

From the repository root on the inference host, use Python 3.11+ with PyYAML installed. These commands read the registry and hardware information without starting inference.

```bash
python3 tools/radiance.py profile --list
python3 tools/radiance.py profile --model nanbeige43-iq8r --pci 0000:03:00.0
python3 tools/radiance.py profile --model qwen4-iq5r --engine v035
```

Replace the sample PCI address with the assigned card. Without a selection the resolver sees supported cards through sysfs, even if the process has a GPU visibility mask. Check ownership and free memory separately. A model name selects a recipe without verifying the local weights.

Read the returned engine, status, evidence and rejected settings. On a matching single R9700 the Nanbeige example returns **reference**, points to the draft YAML and leaves launch false. Follow the linked model guide. **Experimental** configurations can be rendered explicitly where a renderer exists. **Fallback** means no tuned match. **Unmeasured** means overrides have invalidated the benchmark claim. The [profile guide](../performance/README.md#render-explicitly) shows YAML and Compose rendering.

## First launch

### vLLM with Compose

Use Docker with Compose and a ROCm-compatible host. In a fresh checkout, copy .env.example to .env and edit MODELS, MODEL_PATH and SERVED_MODEL_NAME. The default expects native FP8 and two cards. Check the [weight format settings](../README.md#target-formats) first. The example binds all interfaces, so restrict exposure before starting it.

```bash
docker compose config -q
docker compose up -d
docker compose logs -f vllm
```

Once ready, check health in a second terminal. Adjust the port if changed. Use the same Compose project for shutdown.

```bash
curl -fsS http://localhost:8000/health
docker compose down
```

### Standalone example with Nanbeige IQ8R

Start in this repository. Use a fresh external scratch directory with adequate disk space. The following builds the standalone base from its own Dockerfile. For exact reproduction prefer the measured image in [the IQ8R receipt](../upstream/nanbeige43/evidence/iq8r.json). A local rebuild may have a different digest.

```bash
KIT="$PWD/upstream/nanbeige43"
WORK=$(mktemp -d "${SCRATCH:?set a writable scratch directory}/radiance.XXXXXXXX")
SRC="$WORK/radiance"
git clone https://codeberg.org/StillDeadcode/radiance.git "$SRC"
git -C "$SRC" checkout --detach 127f164786e107d2c93c7021d9711db1c06a4a43
docker buildx build --load --target runtime --build-arg GPU_TARGETS=gfx1201 \
  --build-arg JOBS=2 -t radiance:nb-127f1647 "$SRC"
```

Follow the [kit build steps](../upstream/nanbeige43/README.md#reproduce-in-a-disposable-build-directory) using the same SRC and WORK. Set STORE to the model root. If you have the exact bundle and plugin already, reuse them. For IQ8R the verifier requires llama_fp8.so. The additional nbscale.so is specific to the FP8 target.

```bash
BUNDLE="$STORE/Nanbeige4.3-3B-RAD2-2840e39d/Nanbeige4.3-3B-IQ8R-DFlash2.rad"
python3 "$KIT/profiles.py" iq8r draft "$BUNDLE" "$WORK" > "$WORK/config.yaml"
```

Stop on any verification error. Check the printed read-only mounts against the following example. Set RENDER to the full path of the assigned render node, for example `export RENDER=/dev/dri/renderD128`. This example uses only that GPU and publishes the API on loopback. Use an unused port.

```bash
docker run --rm --device /dev/kfd --device "${RENDER:?set assigned render node}" \
  -p 127.0.0.1:18746:8000 \
  -v "$WORK/config.yaml:/settings/config.yaml:ro" \
  -v "$WORK/llama_fp8.so:/opt/radiance/share/radiance/architectures/llama_fp8.so:ro" \
  -v "$BUNDLE:/models/nanbeige.rad:ro" radiance:nb-127f1647 --config /settings/config.yaml
```

In a second terminal, check the model ID and request a short completion. Stop the foreground container with Ctrl+C when done.

```bash
curl -fsS http://127.0.0.1:18746/v1/models
curl -fsS http://127.0.0.1:18746/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"nanbeige","prompt":"The capital of France is","max_tokens":12,"temperature":0}'
```

The bundle contains the assistant. Choose **target** instead of **draft** when generating the YAML to turn speculation off. The draft profile requests seven proposals solo and automatically shortens to three at two decoding sequences. The separate **lora** profile disables speculation. Its IQ8R support requires applying the [runtime patch](../upstream/nanbeige43/iq8r-lora.patch) and mounting the rebuilt executable as described in the adapter guide. The base image alone lacks that change.

## Interpret the numbers and extend the kit

* [Nanbeige IQ8R](../upstream/nanbeige43/results.csv) reached 780.2 aggregate output tokens/s across 32 clients with short drafts versus 704.2 target-only on one R9700 at 512 input and 128 output tokens. The former averages 24.4 per client including prefill.
* [Muse INT4 Efficient](diagnostics/MUSE_FLAGSHIP.md) measured 124.3 and 204.6 weighted BetterBench decode tokens/s on one and two R9700s respectively. Decode excludes first-token delay. These numbers use a different workload and metric from the Nanbeige example.
* Admission and maximum context are independent ceilings. Check actual active requests, queue time, cache reuse, first-token latency and end-to-end throughput. A speed result cannot establish numerical parity.

When a plugin hash differs, check the source pin, compiler and plugin path. Keep rebuilt artifacts separate and repeat the relevant controls before updating evidence. To roll back, restore the prior image, mounts and configuration together. For new models, consult the [optimization catalog](diagnostics/RADIANCE_PERFORMANCE_CATALOG.md), [registration checklist](../performance/README.md#add-or-update-a-profile) and [testing policy](maintenance/TESTING_POLICY.md). Keep experimental settings opt-in until the [release gates](maintenance/RELEASE_POLICY.md) pass.
