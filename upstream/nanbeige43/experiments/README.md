# Replaying the IQ8R experiments

These scripts build **research-only** overlays against the [pinned standalone sources](../README.md). Keep the source checkout pristine. Complete the kit's build.sh first. Use Bash on the same gfx1201 build host with the pinned ROCm development image available, passwordless Docker via sudo and a dedicated scratch directory. Neither build mounts GPU devices.

```bash
mkdir "$WORK/tune123"
cp "$KIT"/experiments/{*.cpp,*.sh,inputs.sha256} "$WORK/tune123/"
cd "$WORK/tune123"
bash kv.sh "$SRC"
bash kw.sh "$SRC"
```

Start from a verified IQ8R draft profile in a disposable container. Set max-num-seqs to 64, max-num-batched-tokens to 8192 and leave the original bundle unchanged. Change one path at a time. Do not overwrite the verified plugin directory.

* E4M3 experiment. Set kv-cache-dtype to fp8. Replace only the architecture mount with the generated llama_fp8.so and mount nbkv.so under /opt/radiance/share/radiance/kernels/. The architecture opts in the Nanbeige descriptor. The attention template uses 256 bytes per KV head pair with no INT8 scale tail. Confirm kv_store_fp8, nbkv_prefill and nbkv_decode in the selection log. Check the device profile for fp8_e4m3 stores and both causal and noncausal reads, then disable profiling before timing. The stock writer takes precedence over the fallback registration.
* IQ8R projection experiment. Keep INT8 KV and the original architecture plugin, add nbkw.so to the kernels directory. Set server.kernels to "nbkw2,glm,libavx,libr4d,spechub,libgeneric,libref". The loader ranks plugins before row priority (core/plugin/select.cpp). Check selection for nbkw2. The original four-wave law is changed to two only for the aligned group-256 K-parallel path at M up to 16, K 3072 and N 21504. The second row keeps the matching tiled weight layout for prefill. Remove the plugin and the hierarchy override for the control.

For numerical checks, use the gated prefill logit capture described in the [LoRA investigation](../LORA.md) with the adapter absent and speculation disabled. The diagnostic executable and raw tensors are external to Git. compare.py takes a BF16 reference directory followed by candidate directories. Each needs tap/base with one line per position (step, row, M, adapter slot, request ID and prefix token IDs), and tap/STEP.bin containing the corresponding full FP32 logits. It checks prefix identity, counts, adapter state and finite logits before computing KL in nats.
