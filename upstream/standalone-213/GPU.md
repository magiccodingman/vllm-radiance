# Standalone 2.13 GPU trial on AI Deploy

Research candidate only. Keep 2.11 binaries and profiles available. The existing measured registry, vLLM distribution and services are unchanged. See [source pins and preparation](README.md). Control uses downstream 741c743 artifacts, candidate uses the 105026d4 integration plus the FP8 include correction in this directory.

## Reproduction

Use the HIP kit builds on isolated R9700s with a fresh experimental lock, no competing jobs and no production traffic. Run one engine at a time. We used the same 2.11 runtime image (b56da29bb342), CPU IDs 1-4, 36 GiB host RAM cap with swap disabled, 4 GiB shared memory, and loopback port 19873. Set HSA_FORCE_FINE_GRAIN_PCIE=1 and HSA_ENABLE_IPC_MODE_LEGACY=0. Use only GPU 0 for TP1. Both PCI devices were reserved for each test.

Use an isolated copy of hip/radiance_home. Copy the plan's architecture over the identically named installed architecture (museglimmer.so or llama_fp8.so) and grouped.so to kernels/museqad.so for Muse. The development image 439edaa8f0c4 supplies libomp.so for libref and libavx. Omitting it broke startup in the older runtime. Precreate bind targets under a read-only home or prepare the tree before mounting. Never replace production plugins. Use the control's corresponding measured binary, plugin and profile. For controls omit draft-hybrid, draft-depth, draft-verify and draft-coupling. Never point a 2.11 core at a 2.13 plugin.

Use the model and adapter mounts from the plan and a fresh private RAD_TRIAL_KEY on both processes. In a bridged container bind internally to 0.0.0.0 but publish only to localhost. Start with radiance --config /settings/config.yaml. The client uses httpx and tokenizers. Set RAD_TOKENIZER_ROOT to the directory containing the two tokenizer folders named in client.py. The profile argument identifies the already running engine. Restart it between commands.

```bash
cd upstream/standalone-213
python3 client.py muse-int4-efficient-tp2-auto {1,4,8,16,32},512,128,{21,22} \
  1,8192,128,81 1,32768,128,82 1,65536,128,83 1,127488,128,84
python3 client.py muse-int4-efficient-tp2-shared-slots
python3 client.py nanbeige-tp1-draft-slots 1,512,128,21 32,512,128,21
```

Each tuple is submitted clients, input length, output length, and history ID. Substitute tp1/tp2 or target/draft. Slot checks require empty slots at startup and use the isolated admin API. Mount the signed Muse fixture cards or the verified step-51 folder below /adapters. With throughput tuples the client loads the first adapter again and leaves it resident until test shutdown. No model or adapter data is included here.

## Decision

Keep !129 experimental. At TP2 C32, aggregate throughput improved 23% initially and 26% on a second paired run without the background CPU compiler. The latter cut p95 TTFT by 2.10 seconds, while mean decode per stream fell from 33.61 to 29.87 TPS. This points to a scheduling tradeoff. The initial C1 control was 108 TPS and repeat 81, so there is no reliable C1 uplift estimate. No change to CPU governor. Both runs used the same workload IDs. Observed TP2 auto rows were 16/8/4/2 on the candidate and 16/8/4 in the first control sweep. Hardware kernel names were not captured.

On TP2 shared, enabling draft-hybrid alone scored 113/432 TPS at C1/C32. Removing explicit coupling and verify and using adaptive depth instead scored 113/463. Fixed shared scored 113/461. One wave each. Do not switch defaults from this screen.

Muse control rejected transformed Q/V at declaration. With 2.13, each rank reported 104 eligible weights and each synthetic adapter loaded four modules. Both TP sizes produced three distinct sets of top-five scores, repeatable through unload/reload and both concurrent orders. The server may serialize submissions. These probes cannot prove all sites independently contribute.

Nanbeige step-51 matched all three top-five probes across versions for each TP size and mode, including off/on/off/reload and zero order mismatches. Both ranks reported 22 eligible weights and each load reported 44 modules at rank 8, alpha 16. With DFlash2 and live LoRA, proposed/accepted counters were nonzero. The first 2.13 draft attempt failed on dflash.fc.weight because quoted headers won over -Ifp8. Force-including the scoped reader in plugins.sh fixed this without changing the default reader.

Full generations diverge even with identical prompts. For example, only 30 of 64 TP2 C32 Muse outputs matched on the repeat. Cross-version changes alone cannot distinguish scheduling, arithmetic or verification. Before promotion, compare first differing token scores with fixed batch composition and history. No certification of output equivalence, raw kernel dispatch, trained Muse adapters, sampled workloads, 256K, optional FP8 Muse draft or other model families. No serving alias or registry change.

## Measured results

See [receipts](results.json) and [build fingerprints](runtime.sha). Keys old and new identify controls and candidates. fixed identifies the corrected Nanbeige plugin. m1/m2 are auto TP1/TP2, a1/a2 are live step-51, s1/s2 are synthetic slot checks. The early newa1target is retained separately. rows on the run is observed policy size, rows within a wave are individual requests. Draft counters are proposed then accepted.

Output TPS includes prefill. Decode TPS is per stream after first chunk. Exact is the count of identical complete 128-token output hashes across versions. Same input IDs are mandatory. Two short waves per concurrency and one long wave per length. These are client loads, not verified active limits.

| Profile | C | Input | TPS old / new | Decode old / new | TTFT p95 seconds old / new | Exact |
|---|---:|---:|---:|---:|---:|---:|
| m1 | 1 | 512 | 63.81 / 64.11 | 72.73 / 73.22 | 0.26 / 0.26 | 1/2 |
| m1 | 4 | 512 | 145.03 / 142.59 | 60.91 / 59.63 | 0.96 / 0.97 | 8/8 |
| m1 | 8 | 512 | 218.72 / 216.24 | 49.54 / 48.62 | 1.80 / 1.80 | 16/16 |
| m1 | 16 | 512 | 258.27 / 267.18 | 33.17 / 31.34 | 4.41 / 3.76 | 23/32 |
| m1 | 32 | 512 | 229.53 / 287.46 | 21.21 / 16.88 | 12.18 / 8.35 | 31/64 |
| m1 | 1 | 8192 | 22.86 / 23.81 | 67.68 / 78.28 | 3.72 / 3.75 | 0/1 |
| m1 | 1 | 32768 | 7.05 / 7.35 | 60.23 / 83.33 | 16.04 / 15.88 | 1/1 |
| m1 | 1 | 65536 | 3.48 / 3.51 | 71.20 / 71.28 | 35.01 / 34.73 | 1/1 |
| m1 | 1 | 127488 | 1.58 / 1.60 | 74.33 / 74.20 | 79.13 / 78.29 | 1/1 |
| m2 | 1 | 512 | 108.15 / 113.80 | 122.81 / 130.47 | 0.15 / 0.15 | 2/2 |
| m2 | 4 | 512 | 270.07 / 261.34 | 120.20 / 118.77 | 0.54 / 0.57 | 7/8 |
| m2 | 8 | 512 | 393.93 / 386.64 | 89.60 / 89.59 | 0.99 / 1.04 | 15/16 |
| m2 | 16 | 512 | 449.13 / 466.36 | 58.52 / 55.12 | 2.50 / 2.19 | 21/32 |
| m2 | 32 | 512 | 403.36 / 495.35 | 39.53 / 29.23 | 7.23 / 4.90 | 33/64 |
| m2 | 1 | 8192 | 35.11 / 43.30 | 81.21 / 160.52 | 2.08 / 2.16 | 0/1 |
| m2 | 1 | 32768 | 11.24 / 12.62 | 58.00 / 133.51 | 9.20 / 9.19 | 1/1 |
| m2 | 1 | 65536 | 5.78 / 6.15 | 90.48 / 137.46 | 20.72 / 19.87 | 1/1 |
| m2 | 1 | 127488 | 2.83 / 2.84 | 88.80 / 132.92 | 43.74 / 44.10 | 1/1 |
| repeat | 1 | 512 | 80.61 / 114.00 | 88.74 / 130.64 | 0.16 / 0.15 | 2/2 |
| repeat | 16 | 512 | 460.18 / 481.10 | 55.28 / 56.20 | 2.35 / 2.05 | 24/32 |
| repeat | 32 | 512 | 408.09 / 513.56 | 33.61 / 29.87 | 6.74 / 4.64 | 30/64 |
| original | 1 | 512 | 100.51 / 106.55 | 112.79 / 120.99 | 0.15 / 0.15 | 1/1 |
| original | 32 | 512 | 436.54 / 468.91 | 27.52 / 25.07 | 5.69 / 4.47 | 17/32 |
| shared | 1 | 512 | 79.91 / 113.11 | 87.94 / 129.44 | 0.16 / 0.15 | 1/1 |
| shared | 32 | 512 | 430.38 / 460.89 | 27.50 / 24.67 | 5.66 / 4.47 | 20/32 |
| a1target | 1 | 512 | 67.62 / 71.74 | 69.20 / 73.51 | 0.06 / 0.06 | 1/1 |
| a1target | 32 | 512 | 700.79 / 855.40 | 39.59 / 39.71 | 2.97 / 2.00 | 8/32 |
| a1draft | 1 | 512 | 140.50 / 149.06 | 149.09 / 158.45 | 0.06 / 0.06 | 1/1 |
| a1draft | 32 | 512 | 794.67 / 914.04 | 53.72 / 47.57 | 3.48 / 2.26 | 9/32 |
| a2target | 1 | 512 | 109.87 / 118.55 | 112.68 / 121.96 | 0.04 / 0.04 | 1/1 |
| a2target | 32 | 512 | 1338.61 / 1433.24 | 62.65 / 64.01 | 1.39 / 1.20 | 8/32 |
| a2draft | 1 | 512 | 248.69 / 268.43 | 266.49 / 289.76 | 0.04 / 0.04 | 1/1 |
| a2draft | 32 | 512 | 1411.85 / 1485.33 | 74.57 / 73.40 | 1.52 / 1.29 | 9/32 |
