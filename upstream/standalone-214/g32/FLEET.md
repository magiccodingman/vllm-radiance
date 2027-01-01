# Dynamic host KV for the Muse TP2 fleet

**Qualified for the pinned native IQ4R V4 + Trial 535 Vision pair on two
R9700s.** See [hardware results and context limits](TP2.md). Single-model
profiles keep their existing behavior. This is an additional host tier,
separate from the older fixed-budget experiment.

## Layout and scheduling

This build retains the G32 global and INT8 sliding codecs, exact wire and
prefix restore. It is separate from the upstream sparse attention stream.
The new tier maps pinned host memory into the same device virtual addresses.
There is no lossy eviction, token selection, disk spill or CPU attention.

1. Prefer a fleet GPU grant, first amortized and then exact. If both fail,
   try the requested growth in host memory. Bound the request by the
   per-rank cap, both ranks' remaining budgets, host and cgroup headroom,
   plus up to one mapping granule per layer for rounding. Reject a request
   too large for either tier and let normal scheduling handle it. Publish
   a new block limit only after both ranks succeed. Withdraw the tentative
   stripes on failure.
2. When a peer asks for memory, leave the guaranteed GPU floor intact.
   Use the existing free-stripe loan and try to move occupied pages for the
   shortfall before prefix eviction or preemption. Charge the lesser of
   the two ranks' successful demotions. Migration is bounded to 256 MiB
   per rank per request. The existing pressure fallback still applies.
3. After one second of cooldown, check for at least 128 MiB of broker room.
   On a grant, promote up to 32 MiB per rank per tick. Sort by current
   live readers, excluding the prefix cache's own reference. This measures
   active use, not historical frequency. Cold host pages can remain mapped
   until reused or released. Back off on an empty scan.
4. Run between batches, drain streams and take the common card pause.
   Copy one granule into temporary destination backing, sync and swap
   mappings. An ambiguous remap or fence failure stops the engine. Failed
   pre-swap allocation leaves the original intact. Device extents alone
   count as VRAM. Host pages survive device parking and release with the
   pool. Neither sliding nor draft pages are candidates for migration.

## Reproduction

From upstream/standalone-214, use the same [pinned tree](../CONCURRENCY.md)
and compiler stack as the original G32 kit. Supply a clean source checkout
at 9de96b5faed138c869a36611e8f269d229454c4c and a new output path.

```sh
python3 prepare_concurrency.py "$SOURCE" "$OUT" --tp 2 --returning --fleet-host
cmake -S "$OUT/src" -B "$OUT/cpu" -G Ninja -DRAD_WITH_HIP=OFF \
  -DRAD_BUILD_TESTS=ON -DRAD_WITH_FFMPEG=OFF -DCMAKE_BUILD_TYPE=Release
ninja -C "$OUT/cpu" radiance tests/device_test tests/mem_test tests/rad_suite_core
ctest --test-dir "$OUT/cpu" --output-on-failure -R '^(device_test|kv_window_test|kv_prefix_state_test|kv_i4r_test|engine_memory_guard_test|fleet_config_test|fleet_guard_test|hostmem_test|mem_test|ckpt_store_test)$'
python3 -m unittest test_kit test_warm test_fleet_host test_fleet_profile
```

The isolated build stacks active-host.patch and fleet-host.patch. The fixed
--active-host tree is unchanged. Never combine the two runtime switches.
Use a clean process, no old snapshots, and no environment inherited from
an experimental launcher. Roll back by unsetting RAD_MUSE_FLEET_HOST_MIB
and restoring the complete [verified G32 bundle](assets.json). Use fleet_profile.py only for the matched dual-model layout.

## CPU qualification • 31 December 2026

Before the hardware repair, all 10 named suites passed on the host backend. Device tests skipped 14
hardware cases. Four new cases executed 130 checks, including four cycles
of byte comparisons across mapping boundaries, parking, freeing, moving
ownership, a failed partial carve and the actual engine callbacks with a
controlled broker. Both logical ranks used host device zero. A 64 MiB
ceiling per rank admitted 26 MiB of host growth each. Low room blocked
promotion. Additional room restored both to device backing. An 8 MiB
recall moved 10 MiB per rank because of granularity. No claim of real GPU
throughput, DMA ordering or physical dual-device parity follows from this.

A first test caught a missed last partial granule. Requiring the entire
granule to be occupied had excluded a safe candidate. The fix confines
the whole mapping to one layer while allowing a partially occupied tail.
A fully fresh preparation reproduced all patched sources byte for byte.

Final GPU-free gfx1201 cross-build (standalone 2.14, ROCm container, no device
nodes, no network). These hashes identify lab artifacts only.

| File | SHA256 |
|---|---|
| fleet-host.patch | 4ce2a6170641dd3addc0a2332241810b9ba34df8c019212403bb795b1b2cd358 |
| hip/bin/radiance | 78e2357aa1e04c9608249176c623d32ce8c5183ef5272ba3dd94177c2ad0ff95 |
| hip/tests/device_test | 9707bdc222dc0c13d7c85633cd1cea112d96b29da87254bd88296b052bdd2888 |

## Reproduction protocol

Use a fresh authorized TP2 window. Acquire both research locks and the
shared experiment lock, verify physical PCI identities and idle state,
and pin the two device UUIDs. Use authenticated loopback and private logs.
Do not start production. Run the selected device test in the same stack as
the server. Capture stderr and exit status, require both devices and no skip.

```sh
RAD_TEST_FILTER=muse_fleet_roundtrip_each_device "$HIP/tests/device_test" >device.log 2>&1
```

Use the exact IQ4R V4 and Trial 535 vision files. Verify plugins, exact
TP2 wire, adaptive width 15, 1,024-token chunks, exact resume, disk towers,
flex true, kv-streaming off, RAD_MUSE_GLOBAL_KV=g32 and i8 windows. Start
with the qualified prefixes, two aliases and 192 MiB **per model per
rank** in RAD_MUSE_FLEET_HOST_MIB (768 MiB maximum additional live
backing for two TP2 models). Unset RAD_MUSE_ACTIVE_HOST_MIB. Compare the
same binary with the fleet switch absent, and retain the pinned main
bundle as the external control. Match headroom, prefixes, prompts and
submission order within each pair. Monitor service and machine memory,
stop before crossing the host reserve and record both cards separately.

- Resident control first. Reuse warm_agents.py OUT 4 36 1 and the same
  traffic on a freshly started candidate with the control directory as
  the final argument. Require no live migration under ample headroom.
- For growth, reduce the lab fleet's available VRAM using the headroom
  setting, derive history count from actual floor and measured free room,
  and require an observed host growth event. No unrelated workloads as
  pressure generators. Repeat in reverse order.
- For a cycle, start the lower-priority model first, keep long requests
  active, then admit the higher-priority vision peer. Release the peer's
  pressure, keep the original history active and check both ranks move
  occupied data back. Inspect timestamps and alias identity. A log pair
  alone cannot prove the same bytes moved back. Require full output parity
  and device byte checks separately. Exercise park/restore and the host cap.
- Capture each pair separately. The offline check below rejects missing
  device runs, missing events or output differences. Set MODE to resident,
  growth or cycle. Review service logs separately for peer responses,
  budget adherence, timeouts and shutdown. Keep failed cases.

```sh
PYTHONPATH=. python3 g32/fleet_gate.py CONTROL CANDIDATE device.log \
  control.log candidate.log --cap 512 --clients 4 --turns 1 --mode "$MODE"
```

Measure cold time, returning TPS, TTFT and token gap tails, preemptions,
host use, and peak running clients. Compare the winning pressure setting
at C32 with both aliases and image reads, using a shared long workspace
before any independent cold rebuild. Require repeatable pressure benefit,
no unresolved output mismatch or memory fault and no material resident
regression before changing profiles. Otherwise keep it opt-in or reject
the candidate. Record measured limits, refresh pins and rollback, and
merge the reviewed change to main only after that decision.
