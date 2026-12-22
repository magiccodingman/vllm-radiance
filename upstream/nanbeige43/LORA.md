# Nanbeige4.3 3B with a live Q/V adapter

For two cards, see the [IQ8R TP2 adapter experiment](TP2.md) and its numerical limits.

Use **IQ8R with INT8 KV** as the starting point for step-51 adapter research on one R9700. It had the closest distribution to the adapted BF16 reference and the highest adapted solo throughput here. The C32 rates were close. The [plain profiles](README.md) retain their existing DFlash2 choices. The [LoRA profile](profiles/lora.yaml) reserves one 8.25 MiB rank-8 slot with speculation and prefix caching disabled. No adapter is loaded at startup.

## Timings

[Measurements](evidence/lora.json) from standalone Radiance 2.11.0 on AI Deploy. Median of three fresh 512-input, 128-output greedy waves after warm-up. TPS includes prefill. C32 counts submitted clients, and share divides aggregate by 32. TTFT is the median of the per-wave medians.

| Target | Adapter | Solo TPS | Solo TTFT ms | C32 TPS | C32 share | C32 TTFT s |
|---|---|---:|---:|---:|---:|---:|
| IQ8R | off | 70.18 | 52.5 | 713.25 | 22.29 | 2.17 |
| IQ8R | on | 67.63 | 57.0 | 673.08 | 21.03 | 2.35 |
| Official FP8 | off | 68.67 | 52.7 | 714.01 | 22.31 | 2.18 |
| Official FP8 | on | 64.87 | 57.1 | 678.71 | 21.21 | 2.29 |

Both engines reported 1.4 seconds for model load. With the engine resident and idle, the first load request took 16.94 ms on IQ8R and 10.51 ms on FP8. Median of four subsequent reloads was 10.24 and 10.38 ms respectively. The first 512-token prompt with one output token and top-five scores took another 55.3 ms on either engine. Adapter files were local. These times exclude transfer and packaging. No switch under active load was measured. Official FP8 weights worked with INT8 KV. This architecture rejected E4M3 KV at startup.

## Fidelity and limits

Mean full-vocabulary KL(BF16 || candidate) in nats over 211 identical positions from 16 prompts, using the same adapter state on both sides. BF16 base supplied greedy answer prefixes up to 16 tokens. All targets used INT8 KV. These general prompts are a small diagnostic outside the training task.

| Target | Base KL | Adapted KL | Adapted top-1 agreement | Cosine of on-minus-off logits vs BF16 |
|---|---:|---:|---:|---:|
| IQ8R | 0.002390 | 0.002005 | 208/211 | 0.693 |
| Official FP8 | 0.016004 | 0.021374 | 204/211 | 0.339 |

Each of five loads per model packed all 88 tensors in 44 Q/V pairs across 22 physical layers with rank 8 and alpha 16. Four fixed histories reproduced full solo logits exactly after unload and reload. All four base and four adapted requests in an eight-row batch matched their respective homogeneous controls bit for bit, including reversed assignments. Batch geometry still matters. At C32, adapted 32-token greedy sequences differed from solo for 2/8 unique IQ8R prompts and 3/8 FP8 prompts with EOS suppressed. Evaluate held-out adapter tasks before promotion. No adapter plus DFlash2 guarantee follows from these measurements.

## Reproduce in isolation

Follow the [build instructions](README.md) for the pinned standalone revision, bundle and private plugins. Use a fresh checkout at that revision for the executable. The [optional patch](iq8r-lora.patch) lets Nanbeige IQ8R fused QKV reuse the existing Hadamard transform on the adapter input factor. The FP8 and BF16 paths use existing LoRA arithmetic. The measured binary also logged tensor packing and included a gated logit probe. Those diagnostic hooks are omitted here. A fresh build requires explicit research opt-in.

```bash
patch -d "$SRC" -p1 --batch --fuzz=0 < "$KIT/iq8r-lora.patch"
cmake -S "$SRC" -B "$WORK/lora-build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DRAD_GPU_TARGETS=gfx1201 -DRAD_WITH_HIP=ON -DRAD_WITH_FFMPEG=OFF \
  -DRAD_BUILD_TESTS=OFF -DRAD_DEFAULT_HOME=/opt/radiance/share/radiance
cmake --build "$WORK/lora-build" --target radiance
mkdir -p "$WORK/adapter"
cp "$CHECKPOINT" "$WORK/adapter/adapter_model.safetensors"
python3 -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))["config"]))' \
  "$KIT/evidence/lora.json" > "$WORK/adapter/adapter_config.json"
BUNDLE="$STORE/Nanbeige4.3-3B-RAD2-2840e39d/Nanbeige4.3-3B-IQ8R-DFlash2.rad"
python3 "$KIT/profiles.py" iq8r lora "$BUNDLE" "$WORK" \
  --adapter "$WORK/adapter" --runtime "$WORK/lora-build/bin/radiance" \
  --allow-rebuild > "$WORK/lora.yaml"
```

Use an ABI-compatible build environment for the serving image. Set CHECKPOINT to the original step-51 safetensors file. The verifier checks the adapter hash and exact configuration, bundle and plugin hashes. Omit `--allow-rebuild` to require the recorded test executable digest too. The adapter is private and excluded from Git.

Use the printed read-only mounts, the generated YAML and a dedicated loopback endpoint as in the parent guide. Provide a fresh private NB_TEST_KEY via the server environment and authenticate the client with that bearer key. Keep the administrative endpoint private. POST to `/v1/load_lora_adapter` with `{"lora_name":"cr020-003","lora_path":"/adapters/cr020-003"}`. Address adapted requests as `nanbeige:cr020-003` and base requests as `nanbeige`. The bare adapter name returned HTTP 404 on the fleet endpoint. Drain requests and POST `{"lora_name":"cr020-003"}` to `/v1/unload_lora_adapter` before reusing the slot. Revert by stopping the experimental container and dropping the extra mounts and profile.
