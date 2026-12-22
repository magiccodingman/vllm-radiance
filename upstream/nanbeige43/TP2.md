# Experimental Nanbeige IQ8R V4 with step-51 LoRA on two R9700s

Use this for a single sharded standalone Radiance 2.11.0 instance when solo latency or pooled KV is the objective. The existing one-card recipes stay the default starting point. **Generation changes with topology and batch shape.** Keep a TP1 reference for evaluation.

## Why startup failed

The original [adapter patch](iq8r-lora.patch) recognized an 8192 by 3072 transformed QKV weight. At TP2 it refused the local matrix before loading the model. Session dual43-WUdpmKnh preserved that refusal. The updated predicate admits the Nanbeige 22-layer i8a8h path with size 4096 by 3072 on either of two row-sharded ranks. It requires ordered Q, K, V parts of 3072, 512 and 512 rows. Explicit per-part spans must match the even partition. The existing FWHT128 input transform, packer, GEMM and rank reductions remain in use.

The step-51 checkpoint has rank 8 and alpha 16. Both ranks need the whole A factor in the transformed input basis. B uses Q rows 0–3071 or 3072–6143 and V rows 0–511 or 512–1023. Local destinations start at 0 and 3584. K stays unadapted. Each tested lane logged all 88 expected module slices across the two ranks with scale 2. These checks establish layout and activation of the adapter. They cannot establish numerical equivalence.

## Reproduce

Build the optional executable from a clean pinned checkout and prepare the adapter as in [LoRA setup](LORA.md#reproduce-in-isolation). Apply the updated patch once. Reserve two idle gfx1201 devices, expose both render nodes and /dev/kfd, and check their PCI IDs against the startup log. Keep the same private loopback binding, authentication and read-only mounts. Generate separate configs and run one at a time.

```bash
for variant in tp2-lora tp2-lora-draft; do
  python3 "$KIT/profiles.py" iq8r "$variant" "$BUNDLE" "$WORK" \
    --adapter "$WORK/adapter" --runtime "$WORK/lora-build/bin/radiance" \
    --allow-rebuild > "$WORK/$variant.yaml"
done
```

Without the explicit rebuild option the tool requires the recorded TP2 diagnostic executable. The tested binary had additional observation hooks, omitted from the patch. A rebuild needs a fresh smoke check. Use the same IQ8R bundle for both arms. Confirm two ranks, exact transport, 22 adapter sites per rank and a 5.16 MiB slot per card. Run the base alias first, load the adapter with the [private API](LORA.md), address the adapted alias, then unload and recheck the base. For rollback stop the isolated instance and restore the previous binary, device visibility and TP1 YAML together.

## Measured scope

[Session dual43-FApWiirn](evidence/tp2.json), lanes a0 and a1. Four CPU cores total, INT8 KV, 8192 token batch budget, 64 slots, max length 65536. The draft lane requests seven proposals and shortens from two active decodes. Both lanes reserve the adapter slot. Each wave used different thread IDs, cold 512-token synthetic prompts, greedy streaming and 128 forced tokens per request. Figures are median wall output tokens/s including prompt processing over three waves per cell.

| Step-51 | Target C1 | Draft C1 | Target C32 | Draft C32 |
|---|---:|---:|---:|---:|
| Off | 115.8 | 276.4 | 1304.2 | 1407.7 |
| On | 109.9 | 244.5 | 1225.5 | 1310.2 |

Drafting lowered planned device capacity from 667408 to 580160 tokens for the logical instance. Do not double these figures across ranks or present them as tested long-context capacity. C32 with LoRA had median first-token waits of 0.87 s target-only and 0.96 s with drafting. Load calls took 24.8 and 19.6 ms respectively with the model already resident.

Each of the [eight prompts](cases.py) repeated exactly in solo 32-token runs within each arm. Solo target and draft agreed on all eight with and without LoRA. Only 4/8 base and 5/8 adapted sequences matched corresponding TP1 controls from dual43-gB1euCEj. In one 32-row batch containing four copies of each prompt, target-only matched solo on 20/32 base and 16/32 adapted rows. Draft matched its own solo on 16/32 and 24/32. These are spot checks with EOS suppressed. Exact transport does not force arithmetic or generation parity across layouts. Hold deployment pending workload-specific evaluation.

Run `python3 upstream/nanbeige43/check_tp2_guard.py` with a C++20 compiler for descriptor acceptance and rejection tests. Run `python3 -m unittest discover -s upstream/nanbeige43 -p test_campaign.py` for receipt, config and pin checks. Retain the original TP1 and adapter references.
