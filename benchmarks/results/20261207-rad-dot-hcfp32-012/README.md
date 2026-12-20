# Fixed-tile BF16/FP32 projection screen

RAD-DOT-HCFP32-012 used one guarded ai-deploy lease from !88 at
d515538eaa0527b267214556ebb32a986480740b. The screening candidate used
16×32×64 BF16 dot tiles, one increasing K-loop without split-K, FP32
accumulation and one BF16 store. It consumed the frozen input and verified
checkpoint-backed low-rank weights through the existing replay. The
candidate was never consumed by the model.

Both ranks failed the first M=1 layer-3 MLP trial at indices 213 and 236,
two of 256 BF16 values. Exact stock solo and the prior batched FP64
diagnostic agreed, and the candidate digest matched prior stock mixed.
Compiled AMDGCN for both ranks had identical digest
16dda2454d140d0a8f3942d4242bf59d7e77b9d67f12454d1efb82f08c2c9afb
and emitted v_wmma_f32_16x16x16_bf16. Stock's exact kernel remains
unobserved, so this does not establish the cause of the stock shape delta.

Both ranks wrote their failed receipts before the strict gate terminated
the diagnostic request with HTTP 500. All four probe-off cases had already
matched their frozen receipts. M=1418, the layer-4 site, the held-out row
and latency sampling were ineligible after the first failure. The previous
residual/injection gates stayed in place, but the incomplete candidate
run did not requalify the full combined assessment.

Keep FP64 as the verified diagnostic reference for the measured rows.
A useful next narrow comparison would observe the stock one-row backend
and its reduction pattern, then replay the known near-rounding cases
with that accumulation order. A compensated/rounding-aware batched
alternative remains a research possibility and would still require
exact stock-solo checks. No broader or serving test was run here.

The exact run leaf is qwen4-phase2-9hTy70hW/rad-dot-hcfp32-012-HiXeeh30.
It includes generated-source fingerprints, both raw failure receipts,
frozen provenance and logs. CPU suite passed 264/264 and control-plane
validation passed.

The lease released its lock with status 1 from the numerical stop. The
watchdog remained clear. Original service returned HTTP 200 and passed
chat, reasoning and tool checks. Smoke receipt SHA-256
caa26d86616455c870a879130cd5603f35b114e44134588db2da9da5ca83603e.
