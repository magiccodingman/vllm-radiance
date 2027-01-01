# Muse G32 • dual-model TP2 hardware results, 1 January 2027

Use 512K as the server ceiling and 256K as the general client budget. Use 512K for roles that need
long-range references and 1M selectively. Queue up to 32 requests. For a
large shared project, aim for at most 16 busy agents if latency matters.
These are routing recommendations, not scheduler changes.

## Native profile

Follow [build and mapping details](FLEET.md) for 2.14 ABI 54. Use both
R9700s, the [G32 plugin hashes](assets.json) and the fleet executable in
FLEET.md. The separate single-model resolver remains unchanged. Before
starting the native service, run `python3 g32/fleet_profile.py NATIVE_DIR`
from the kit with Python 3.11+ and PyYAML. It checks relevant settings and
hashes, then prints the two environment entries. It does not check leases,
service confinement, auth, the entire YAML or all runtime libraries.
Keep GPU guards and verify the full service manifest independently.

- Base SHA-256 0a5bdb87b6f94a9201601771944881784944a1f34eb1fbec763eb66fad3a4e45.
  Use the [adapter export instructions](../../muse-adapters/README.md)
  with HF magiccodingman/Muse-Glimmer-1.5-30B-INT4-QAD-Uncensored-Adapter
  a586689bef3735b222383002fe9170ea1ce7c441. The universal payload SHA-256
  is 552c1137e898189f497d2629187ad290023192b065aaff63f5ceff72bad58176.
  The bound file starts 063cb01e. The complete exported RAD2 starts ffea8fe6.
  A bound sidecar loads 36 replacements but disk tower reads fail on the
  first edited image (HTTP 500). Use the full export with no overlay.
  Base, edited and restored base image probes recovered their reference codes.
- Both models preloaded and flexible. Shared max-in-flight 32, 524288
  tokens per request, 1024 / 4096 token chunks for base / edited, adaptive
  DFlash2 width 15, short threshold 3, exact TP wire, disk vision with 4096
  patches, 40 / 8 tip-only checkpoints, 30720 / 1024 MiB inactive host KV.
  Keep sparse kv-streaming off and unset RAD_MUSE_ACTIVE_HOST_MIB.
  Use RAD_MUSE_GLOBAL_KV=g32 with i8 windows and RAD_MUSE_FLEET_HOST_MIB=512.
  This can map 2 GiB total across two ranks and both models. Require
  54 GiB available before startup, a 55 GiB service limit, no service swap
  and an 8 GiB machine reserve. Monitor live use. C32 vision pressure reached
  9.19 GiB minimum sampled available, not a guarantee under every workload.
  For rollback unset the fleet switch in a stopped process and restore
  the original G32 executable and manifests. Never reuse stale snapshots.

## What changed under pressure

[Measurements](fleet_results.json) are whole-wave generated tokens divided by
wall time. Compare rows horizontally. Each return emits 156 tokens/client
after cold priming. C8 and C32 use independent synthetic histories, 65536
maximum, two models resident, 11500 MiB headroom **only in the lab** to
trigger denials. Default headroom is 768 MiB. Do not copy the pressure setting.

| Clients / history | Control TPS | Fleet TPS | Control p95 TTFT | Fleet p95 TTFT | Zero-hit returns |
|---|---:|---:|---:|---:|---:|
| C4 / 36K normal | 161.6 | 160.2 | 2.31 s | 2.37 s | 0 → 0 |
| C8 / 61K first | 13.9 | 163.1 | 89.01 s | 5.79 s | 4 → 0 |
| C8 / 61K reversed | 17.8 | 162.7 | 68.68 s | 5.77 s | 3 → 0 |
| C32 / 16K with vision probes | 84.9 | 188.3 | 51.84 s | 17.80 s | 8 → 1 |

Pressure wins are avoided rebuilds. C8 cold took 174 vs 164 seconds.
C32 control logged a five-second queue stall during cold processing,
then recovered. Discard its cold speed comparison. No reset was observed.
C32 candidate reached 460 MiB mapped on rank zero. No output differences
in paired cold or returning IDs. Initial resident and first C8 used the pre-repair
fleet executable 5b2d0bd7… and did not invoke demotion. The second C8,
C32 and successful cycle used the final build. Higher headroom trials
(12030 and 12350 MiB) parked the base during preload and were rejected.

Use warm_agents.py OUT CLIENTS KIB 1 [REFERENCE] and fleet_gate.py
as in FLEET.md. For C32 run vision.py fleet first. Preserve raw logs
privately. The lab aliases are muse15 and trial535. For the cycle use
PYTHONPATH=. python3 g32/peer_cycle.py OUT with trial535 preload false,
priority 10, ttl 2s, park unload and 11680 MiB headroom. Delay the peer
until the return. Arriving during early prefill caused no migration.
Originally the mover picked empty stripes the free loan also needed.
Both ranks moved 210 MiB but the base parked. Excluding empty pages and
allowing for layer alignment freed 388 MiB including 236 MiB migrated per
card. Each promoted 182 MiB again and kept 54 MiB cold. The peer took
4.23 s vs 4.34 s unrestricted. The original pressure control aborted
four streams after 30 s waiting to park. Compare the four candidate
4-cycle.*.json token arrays against the complete unrestricted original
control instead. All 6144 IDs matched. Separate AQL byte roundtrips
passed four cycles per card (106 checks). All ten CPU suites passed.

## Cached workspace, independent of the pressure test

Run PYTHONPATH=. python3 g32/depth.py OUT with the tokenizer and loopback
credentials from the lab protocol. Use the pre-repair fleet core for both,
1,048,576 maximum, 4096 chunks on both, fresh server per precision,
global G32 plus fleet 512 vs neither variable for INT8. No pressure migration
was needed. Each stage reuses the previous history, with 157 new prompt IDs
per branch and 156 generated tokens. Peak active counts reached the
requested concurrency and no preemptions were observed. One timed wave
per cell. Numbers below are G32/I8 vs I8/I8 aggregate wall TPS.

| Shared tokens | C4 | C8 | C16 | C32 | G32 median TTFT C16 / C32 |
|---:|---:|---:|---:|---:|---:|
| 126976 | 254 / 241 | 307 / 310 | 356 / 361 | 318 / 331 | 1.75 / 3.37 s |
| 258048 | 182 / 186 | 211 / 218 | 236 / 244 | 204 / 214 | 2.59 / 5.01 s |
| 520192 | 141 / 146 | 136 / 145 | 145 / 153 | 118 / 124 | 4.36 / 8.37 s |
| 1044480 | 81 / 90 | 81 / 84 | 82 / 85 | 65 / 68 | 7.97 / 15.62 s |

The 13 global layers take 4160 vs 6760 bytes/token across TP2. Independent
C16 × 1M histories would need 65 GiB for G32 globals alone, beyond both
cards combined. Shared C32 × 1M does not demonstrate that capacity.
All 64 greedy replies matched across modes. All requested values were
correct, with 61 literal matches. Three included an extra lib_ prefix.
These nested cases are correlated. Some link questions share a unique
terminal, so retrieval may suffice. They cannot certify reasoning at 1M.

## Retrieval stress and higher concurrency

A separate NVIDIA/RULER db43f92 NIAH subset used eight UUID keys and
eight UUID values in a UUID haystack. Run deep_inputs.py beside the
tokenizer and RULER checkout, then deep_test.py TAG 128 256 512 1024
in the lab (create data/ first). Same dual-model 1M plan as depth.py,
final build, temperature zero. Each length has one fresh prompt. This
is a diagnostic, not an official RULER score or a statistical cliff.

| Tokens | G32 values found | Cold wall time |
|---:|---:|---:|
| 128941 | 8/8 | 47 s |
| 259662 | 8/8 | 116 s |
| 523657 | 8/8 | 325 s |
| 1045905 | 7/8 | 1013 s |

At 1M the second key, around 96% of the text, got a distractor value
from around 33%. Replaying the same token hash on INT8 recovered all
eight in 1008 s. Lower lengths did not receive this extra INT8 replay.
One difference establishes sensitivity, not general superiority.

For width.py OUT 64 or 128 keep the same two-model setup with 262144
maximum. Set scheduler max-in-flight and base max-num-seqs to the requested
width, base chunk 4096, checkpoint slots 72 / 136, prefix MiB 27648 / 22528.
Leave edited model at 32. The HTTP connection pool permits 160 sockets.
For the 128-slot process, 258048 shared tokens + 157 new and 156 out:

| Clients | Sampled peak | Wall TPS | Equal share | First token median / p95 |
|---:|---:|---:|---:|---:|
| 16 | 16 | 185.1 | 11.57 | 5.12 / 7.34 s |
| 32 | 32 | 203.8 | 6.37 | 4.96 / 9.26 s |
| 64 | 64 | 152.1 | 2.38 | 9.78 / 18.24 s |
| 128 | 126 | 150.4 | 1.17 | 19.62 / 36.63 s |

The first C16 wave had 4096 fewer cached tokens than the equivalent
depth test. C64 on its own 64-slot launch reached 152.2 TPS. No swap or
preemptions were observed in these shared runs. On independent short
histories below 4096 tokens the return recorded zero hits and reached
116.2 / 126.7 TPS respectively. The C64 and C128 prompt distributions
differ here. Do not infer an advantage from that comparison.

Final resident repeat (fin1) used the repaired executable in both
arms. With 512 MiB enabled vs unset it returned 160.1 vs 160.3 TPS,
zero migrations, equal input hashes and token IDs. All production
settings in this document refer to offline staging, not a live rollout.

Run width.py OUT 128 boundary against a fresh instance to seed 128
independent 4352–4479 token histories. Revisit nested subsets of those
histories with 157 new IDs and 156 generated. Every return recovered
4096 cached tokens. C16 / C32 / C64 / C128 reached 488.9 / 517.5 /
487.7 / 437.4 TPS with first-token medians 1.41 / 2.74 / 5.43 / 10.89 s.
Peak active counts were 16 / 32 / 64 / 126. This is a separate workload,
not a controlled attribution of the earlier misses to chunk size alone.

The native profile accepts matching 256K limits on both aliases for
existing deployments. For 512K set max-model-len to 524288 on each
alias. Keep the normal client budget at 262144 and opt selected roles
into the larger window. The 512K cached measurements share a prefix.
They do not establish capacity for 32 independent full histories.
