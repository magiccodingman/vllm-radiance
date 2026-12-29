# Muse Glimmer 1.5 30B INT4 QAD IQR V4 on R9700

[Public artifacts](https://huggingface.co/magiccodingman/Muse-Glimmer-1.5-30B-INT4-QAD-IQR-V4) · [File pins and profile observations](../../../upstream/standalone-214/iqr-v4.json) · [Run receipts](measurements.json)

Use IQ4R as the starting point. It delivered the highest opening C1 throughput on both topologies. IQ2R pushed the most aggregate tokens at C32, with a small advantage over IQ4R and different outputs. The older Efficient artifact has its own [historical controls](../../../upstream/standalone-214/GPU.md). The earlier and refreshed weights are distinct.

## Text speed profile

Aggregate streaming output tokens per wall second, including prefill. Opening C1 after warmup. Every primary wave reached its intended concurrency. TTFT measures time to the first nonempty streamed chunk. Acceptance counts are server counter deltas. VRAM is maximum observed device usage including allocated KV pools at two-second sampling, so it can miss transient peaks. The single GPU filled spare space with cache. These figures do not measure the file size or guaranteed simultaneous full contexts.

### TP1

| Run | C1 | C4 | C8 | C16 | C32 | C32 p95 TTFT ms | C32 median user TPS | C32 accepted / drafted | Peak GiB per card |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| IQ4R | 178 | 336 | 440 | 569 | 617 | 2790 | 19.7 | 3894/4496 | 31.01 |
| IQ4R repeat | 175 | 332 | 425 | 558 | 611 | 2656 | 19.4 | 3856/4451 | 31.01 |
| IQ3R-L | 159 | 338 | 445 | 580 | 624 | 2628 | 19.8 | 3893/4429 | 31.00 |
| IQ3R | 164 | 366 | 432 | 577 | 636 | 2631 | 20.1 | 3936/4362 | 31.00 |
| IQ3R-S | 156 | 350 | 431 | 556 | 627 | 2626 | 20.0 | 3905/4438 | 31.00 |
| IQ2R-L | 146 | 345 | 444 | 563 | 632 | 2619 | 20.1 | 3864/4499 | 31.00 |
| IQ2R | 152 | 350 | 456 | 584 | 640 | 2617 | 20.3 | 3866/4453 | 31.00 |

### TP2

| Run | C1 | C4 | C8 | C16 | C32 | C32 p95 TTFT ms | C32 median user TPS | C32 accepted / drafted | Peak GiB per card |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| IQ4R | 321 | 599 | 785 | 982 | 1067 | 1555 | 33.8 | 3849/4452 | 23.27 / 23.25 |
| IQ4R repeat | 318 | 596 | 781 | 976 | 1064 | 1566 | 33.7 | 3846/4456 | 23.27 / 23.25 |
| IQ3R-L | 293 | 595 | 789 | 990 | 1078 | 1559 | 34.2 | 3884/4425 | 22.73 / 22.71 |
| IQ3R | 297 | 624 | 784 | 1000 | 1100 | 1558 | 34.8 | 3930/4364 | 22.18 / 22.16 |
| IQ3R-S | 289 | 600 | 785 | 961 | 1089 | 1532 | 34.7 | 3909/4425 | 21.66 / 21.64 |
| IQ2R-L | 264 | 570 | 786 | 963 | 1095 | 1531 | 34.6 | 3840/4465 | 21.06 / 21.05 |
| IQ2R | 262 | 599 | 811 | 997 | 1101 | 1549 | 34.9 | 3860/4458 | 20.52 / 20.50 |


## IQ4R controls

The numerical engine, libr4d and grouped head differ from the speed kit. Compare draft on/off within the numerical build. Compare short-block settings within the speed build. Each control below ran once per topology. Shared inputs do not force identical generated trajectories.

| Run | C1 | C4 | C8 | C16 | C32 | C32 p95 TTFT ms | C32 median user TPS | C32 accepted / drafted | Peak GiB per card |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Numerical TP1 auto | 164 | 320 | 399 | 502 | 532 | 4858 | 16.7 | 3825/4338 | 31.01 |
| Numerical TP1 off | 31 | 116 | 210 | 355 | 484 | 4834 | 15.1 | off | 31.01 |
| Numerical TP2 auto | 316 | 561 | 686 | 787 | 900 | 2882 | 28.2 | 3815/4337 | 23.27 / 23.25 |
| Numerical TP2 off | 59 | 215 | 372 | 643 | 875 | 2779 | 27.4 | off | 21.71 / 21.69 |
| Speed TP1 short from 2 | 175 | 298 | 425 | 562 | 524 | 2644 | 16.7 | 5833/7164 | 31.01 |
| Speed TP2 short from 2 | 319 | 535 | 777 | 976 | 949 | 1559 | 30.4 | 5816/7140 | 23.27 / 23.25 |

Keep the existing adaptive policy. The short-from-2 alternative lost throughput at C32 on both workloads on both topologies. Its mixed C4 advantage reversed on the shared-prefix input. The evidence does not justify another global setting. At high concurrency, draft acceptance alone is a poor predictor of wall throughput.

### Mixed requests

Separate 512-token prompts with 128 forced output tokens, alternating code, planning, SQL and scheduling. Values show both runs at the endpoints. Digest agreement counts complete generated sequences across scheduler choices at fixed TP. Disagreement can change throughput.

| Topology and draft policy | C1 | C4 | C8 | C16 | C32 |
|---|---:|---:|---:|---:|---:|
| TP1 auto | 73 / 65 | 176 | 233 | 287 | 296 / 301 |
| TP1 short from 2 | 73 / 65 | 184 | 238 | 279 | 271 / 268 |
| TP2 auto | 130 / 130 | 306 | 416 | 500 | 510 / 515 |
| TP2 short from 2 | 130 / 130 | 326 | 424 | 502 | 475 / 476 |

Matching digests across scheduler settings covered 54/94 at TP1, 55/94 at TP2.

## Vision on local NVMe

Separate four-slot runs. Each TP and tier read all three synthetic shipment IDs and banner colors correctly, including a concurrent text request. Seconds include generation. Cold means first image after server startup and a text prompt. The OS page cache was not flushed. The second image was new. This is a functional probe, not an OCR accuracy suite or a measurement of the eviction deadline.

| File | TP1 first / warm / with peer (s) | TP2 first / warm / with peer (s) |
|---|---|---|
| IQ4R | 3.036 / 1.619 / 2.168 | 2.477 / 1.365 / 1.738 |
| IQ3R-L | 2.674 / 1.569 / 2.215 | 2.087 / 1.49 / 1.787 |
| IQ3R | 2.46 / 1.559 / 2.37 | 2.127 / 1.443 / 1.864 |
| IQ3R-S | 2.29 / 1.514 / 2.256 | 2.086 / 1.333 / 1.78 |
| IQ2R-L | 2.437 / 1.696 / 2.242 | 2.103 / 1.595 / 1.768 |
| IQ2R | 2.411 / 1.978 / 2.449 | 2.265 / 1.548 / 1.904 |

## Reproduction and limits

- Base code `809f287f`, standalone Radiance 2.14 ABI 54 on gfx1201 with the [pinned speed assets](../../../upstream/standalone-214/profile.json). All six DFlash2 Vision files passed the model repository SHA256SUMS checks on local NVMe. Select the file by hash with the [resolver](../../../performance/README.md#refreshed-muse-iqr-v4). Keep the API key private, bind to loopback, check leases and free memory, and isolate the selected render nodes. Each run used four CPU cores, 36 GiB host memory limit and zero additional swap. Restart the server between configurations.
- Use `--set mm-max-patches=0` for text. INT8 KV, exact TP wire, 131072 max length, 32 slots, 4096 batched tokens, 2048 MiB prefix cache, 16 checkpoint slots, auto plugin, shared packed head and 15 proposals with `draft-short-from: 3`. The patched engine selects 16/8/4/2 verification rows as load rises. The short-from-2 control changes only that threshold, bypassing the adaptive path. For the [numerical control](../../../upstream/standalone-214/INVARIANCE.md) use the separate numerical binaries. For target-only set proposals to zero and omit draft options.
- Use [traffic.py](../../../upstream/muse-meta/traffic.py) with the authenticated loopback client (set the base and chat ports to 19883, use the RAD_TRIAL_KEY bearer header and disable proxy inheritance). Create a fresh result directory with `tasks` containing `chat` and `custom.json` containing `[[1,171,32],[1,171,256],[4,171,256],[8,171,256],[16,171,256],[32,171,256],[1,171,256]]`. Run the script with that directory as its argument. Greedy, ignore EOS, shared token prefix with position 150 varied for peers. The first 32-token warmup is excluded. The last C1 is a cooldown check only. The active gauge may still include prior requests during cooldown.
- Use [client.py](../../../upstream/standalone-214/client.py) for mixed traffic with the pinned tokenizer and arguments `muse15 1,512,128,21 1,512,128,22 4,512,128,21 8,512,128,21 16,512,128,21 32,512,128,21 32,512,128,22`. Run [probe.py](../../../upstream/standalone-214/probe.py) with argument `v5-vision-1` or `v5-vision-2` for media. Restore the default 4096 patches, 262144 context cap, four slots, 1024 MiB prefix cache, eight tip-only checkpoints, KV streaming off and disk placement with a 300000 ms hold. The first text setup attempt combined zero patches and disk placement. Startup correctly rejected it. The text profile omits placement.
- Run keys in the receipts use `v5` followed by p/s for IQ4R TP1, q/r for TP2, or tier and TP for smaller files. Numerical runs c/d have DFlash2 and f/e have it disabled (TP1/TP2 respectively). `im` denotes vision, `static` denotes short from 2, and `mix` denotes distinct prompts. Config hashes refer to loopback YAML before changing the in-container listen address for loopback-only port publishing.
- Eight short sanity completions matched between TP counts within each tier. IQ3R-L matched IQ4R. IQ3R, IQ3R-S, IQ2R-L and IQ2R differed from IQ4R in the fourth response. These are comparisons across weights. The model publisher also observed some smaller-tier greedy differences with the drafter on versus off. Do not transfer the older model's numerical qualification to these files. No assertion of general quality, cross-TP identity or sustained long-context throughput.
