# Efficient Muse 30B with DFlash2 on gfx1201

22 December 2026. Research catalog extension to the [Meta comparison](MUSE_META_PERFORMANCE.md).
Uses the [Builder overlay and conversion](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/tree/0b5fc2e0673a775523843fa21004cc3f091eeea3/upstream/qad-iqr)
from !118 unchanged. See [new streaming receipts](../../benchmarks/results/20261222-muse-efficient/receipts.json).
This work selects experimental schedules and placements. No default changed.

## Transfer and limitations

Use mix-efficient-df.rad from the INT4 QAD conversion and efficient-df.rad from NVFP4.
The original packed vocabulary is retained with a mixed IQR V4 trunk. This differs
from both the W4A16 adapter and the NVFP4 to MXFP4 FP8 path in !117. No claim of
W4A8 execution here. The two conversions have different teachers. The published
KL measurements do not rank them against one another. The source campaign
reported 30/33 whole sequences exact against each respective TP2 target with
speculation. Keep speculative serving experimental. Text only.

## Reproduce

1. Match !118's standalone image, component ledgers, architecture and kernel.
   Use read-only mounts for the target file at /models/muse.rad and the overlay
   files at /opt/radiance/share/radiance/architectures/museglimmer.so and
   /opt/radiance/share/radiance/kernels/museqad.so. The SHA-256 values in each
   receipt are architecture then kernel. With chat, also mount the !118 recipe
   at /recipes/muse-false.jinja (SHA-256 f8ad1dae544f41d02e980f219d48a2a917548eb405c3845a4e05f5837989ce2c).
2. Use each receipt's config string as /settings/config.yaml with radiance
   --config /settings/config.yaml. Respect the host experimental lease, device
   checks, memory guards and service restoration. Bind only loopback 18746.
   TP2 used four CPU cores, 36 GiB host limit and both render devices.
   Replicas used two cores and 18 GiB each, independent render devices and
   ports 18746 and 18747. The first card handles odd request numbers.
3. Copy traffic.py, prefix.json and sanity.json from upstream/muse-meta to
   an empty client directory with httpx. Write the config there too. Set
   tasks to pair for two replicas, chat for a templated singleton or single
   for a raw singleton. For waves.json use [size,context,count] triples from
   rows in order, skipping the initial automatic pair warm-up for replicas.
   Run python traffic.py . and retain JSON lines. Pair smoke metadata was
   expanded after the first run. A sampled running gauge may lag the last
   wave. Ignore warm-up peaks and values above submission count.

## Observations

All C numbers below mean separate clients. Each short prompt uses 171 input
and 128 output tokens. Other peers differ at token 150. The same switch
proposes 15 draft tokens and shortens from three active decodes. All runs
use INT8 KV, exact TP wire where applicable, and no prefix cache.

| TP2 32 slots | C1 | C2 | C8 | C16 | C32 | p95 first C32 | 8K C4 | 32K solo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| INT4 Efficient |222.5|361.5|638.3|730.1|712.0|2.25s|50.3|12.9|
| NVFP4 Efficient |119.7|246.5|525.5|655.3|673.2|2.20s|45.2|12.6|
| Prior IQ8R |195.2|353.1|586.9|778.3|1,007.9|1.83s|52.6|13.3|

abGRm3pG vs DGf4DwNc a1. IQ8R has a different vocabulary implementation and
vision residency. INT4 gains solo speed while IQ8R retains a throughput lead.
In EeJEVjRN, fixed seven reached 490.4 and 404.4 at C4 respectively, vs 314.5
and 260.0 with fixed three. Halving the scheduler budget to 1,024 with the
switch reduced C32 to 638 and 573. Keep 2,048. NV solo 150.6 in !118 was a
different submission path. The 1,024 switch repeated at 119.3 and 118.0 here.

## Replicas and the 64-slot follow-up

4jII7QGq used one replica per device. INT4 achieved 880.8 then 859.0 at C32,
NV 803.4 then 779.7. C64 peaked at 64 active with lower aggregate 812.6
and 748.0, and p95 TTFT 4.67 and 4.73 s. Four 8K requests reached 59.2
and 63.8. On one client only one replica worked, delivering 147.2 and
109.1 vs 222.5 and 119.7 for the earlier TP2 configuration. Each replica
has its own cache. Preserve client affinity if enabling prefix reuse later.

NRiZZG2f used one TP2 server with 64 slots, max model length 131072, the
template override and the 2048-token switch. It also tested a short chat.
Both checkpoints returned an empty visible response at 64 tokens and
reasoning none (length finish), then 42 with low reasoning and 512 allowed
tokens (stop after 32). Two settings changed. A 200 alone is inadequate.
Raw completions in the main panel ran without the override. The eight
answer sanity panel reproduced 6/8 INT4 and 7/8 NV. No chat or numerical
promotion. Compare per-wave accepted and drafted counter deltas, not
cross-engine KL or raw speed alone.

TP2 64 slots observed INT4 220.8 solo (218.2 repeat), 400.2 C4, 702.2
C16, 707.4 C32 and 809 C64. NV reached 150.1 (149.4 repeat), 321.1,
648.8, 672.5 and 766.4 respectively. The Builder solo result reproduced
in this panel. Several settings changed, so do not credit the slot count
alone. Both reached 64 active, with p95 first token over six seconds.
At 127872 input and 128 generated, INT4 and NV completed in 46.76 and
47.24 s, first token at 43.32 and 43.44 s. The long run was solo only.

Prefer the INT4 TP2 switch for interactive testing. For a busy pool of
converted agents test two replicas around 32 total. IQ8R retains the best
32-stream result and remains the existing recommendation. The next useful
test would hold the template and warmup fixed while varying the slot count
on NV, and compare longer independent agent histories. No proof of
full-context concurrency, chat correctness or numerical repair.

Independent direct-read SHA-256 after the runs matched both !118 ledgers.

- mix-efficient-df.rad `cd7bce5059afd03d7690bc0bee94a098998c25f46a7ece3a32fcc31c16fa0f70`
- efficient-df.rad `658e20461e5b19f5aea596cf2f025554d33080f5e8709db62583aca9f5df6391`

[INT4 Efficient tuning and grouped output kernel](MUSE_INT4_TUNING.md)
