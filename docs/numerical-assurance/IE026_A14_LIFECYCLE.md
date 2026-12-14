# IE-026-A14 · Research lifecycle

[Assignment](https://docs.google.com/document/d/1SYeo2zdbXX3gG4Pb36SIKIxtVJBJdt_Th3SvlxQAneE/edit)
· [Preserved A12 checkpoint](https://drive.google.com/open?id=1qdIhaqBcmS0Z-NX73BFYPKv9INQ0PV7U)
· [A13 workflow audit](https://drive.google.com/open?id=12k6aZZI-5u9umYnUNqa5OkIG2_NDKCK_)

## Archived startup profile

The last A12 Qwen4 TP2 eager DFlash2 run gives a baseline of
61.33 seconds from target launch handoff to the bracket, 24.26 seconds
for the bracket and drain, and 88.98 seconds from drain to restored
streaming smoke. The target container logged HTTP startup at 49.59
seconds from Docker start. Each rank reported about 14.84 seconds for
model load. The bundled engine profiling, KV creation and warmup
reported 4.71 seconds. The roughly 11.7 seconds between HTTP startup
and the observed bracket includes health observation, smoke and
packaged-manifest admission. Those three components have yet to be
timed separately.

The experimental control took 79.97 seconds from Docker start to
HTTP startup and 83.30 seconds through final smoke. Its rank model-load
timers were about 46.95–46.98 seconds and its bundled engine timer was
9.61 seconds (including 0.11 seconds compilation). These periods
belong to a different container and profile. Rank timers overlap and
must never be summed. The archived baseline does not establish cold or
warm cache state or independent checkpoint read, upload, allocation and
weight transformation times.
[Machine-readable baseline](../../benchmarks/results/20261214-ie026-a14/archived-lifecycle-baseline.json)
· [Startup log extractor](../../benchmarks/results/20261214-ie026-a14/profile_startup.py)

First measure monotonic boundaries around the existing smoke helper
and in the guarded launcher, without changing readiness criteria.
Measure successive panels independently of startup and final
restoration. Maintain separate stages for transition, profile load,
warmup, request execution, drain and final restoration. Add
worker-side profiling only where these timers leave a material
unattributed span.

## First resident-session compatibility boundary

The existing observer is deliberately single use. It retains
in-process counters, an active packet and per-family arenas. Drain
sets a process-local latch and writes rank records with exclusive
creation. Moving files or toggling the capture marker alone cannot
start another valid panel. Start with two eager panels on the same
checkpoint, image, runtime, TP degree and cache policy. Use a
rank-observed panel identity, drain acknowledgments, a quiescent
transition and per-panel capture roots with explicit empty and stale
identity controls. Reset all mutable capture state while preserving
the existing budget and proving both ranks see the same identity.
Engine allocation identity and request-state correctness still need
independent checks. Retain the A12 archived controls and keep the
original endpoint restoration at session exit. Graph capture,
kernel code changes and model switches require separate admission.

## Surrogate baseline inventory

A read-only scan of the designated model tree found a stored
Qwen3.5 0.8B BF16 checkpoint. Its config declares
`Qwen3_5ForConditionalGeneration`, hidden size 1024, 24 decoder layers,
18 linear-attention layers and six full-attention layers. Its one
safetensors file is 1,746,942,600 bytes. No matching 2B or 4B config
was found within the scanned depth of four. No downloads occurred.
The 0.8B checkpoint can exercise lifecycle and GDN/full-attention
interfaces. Treat kernel, layout, speculative, cache and descriptor
coverage as unverified until dispatch and identical-operand comparisons
establish them. It supplies no Qwen4 HyperConnection, Engram or MXFP4
coverage.

## First guarded resident Qwen4 result

One eager TP2 session ran the same authenticated DFlash2 fixture twice.
Each panel performed the full off/on/off bracket then drained to a
separate directory. Both rank acknowledgments passed for both panel
identities. Each panel reproduced all three archived wires, 36 logical
packet receipts, eight decoder frames, eight verifier frames and 268
projection records against the separate-lifecycle run. Request owner
identifiers and physical cache slots changed as expected. One raw
sampled-buffer digest changed per panel while accepted IDs and verifier
arithmetic fingerprints matched the archived execution. The archived
raw solo/peer logit mismatch remains present. This experiment exercised
the same policy twice and provides no evidence for changing a captured
graph, swapping kernels or reloading a different checkpoint.

The session took 194.82 seconds from stopping the prior endpoint through
verified restoration, or 97.41 seconds per bracket and approximately
73.1 seconds per bracket excluding the request and drain waves.
Transitions took approximately 0.10 seconds each. The prior single
bracket took about 174.57 seconds starting at target launch, excluding
initial shutdown. This comparison uses one resident session and one
archived run with uncontrolled filesystem cache, so it is preliminary.
The root SATA device was not used for research artifacts. The original
endpoint passed final health and streaming checks and the exclusive
lease was released. No workstation GPU use.
[Timing and matched-evidence receipt](../../benchmarks/results/20261214-ie026-a14/resident-eager-two-panels.json)

The resident driver is invoked inside the existing guarded A12 wrapper
after target smoke and admission. It uses the same request driver and
frozen wires as the archived run. Stage two independent observer
directories with the same pinned marker inventory and mount their
parent as the observer root. Select resident mode only for this
eager TP2 diagnostic image. The outer wrapper remains responsible for
expiry, cancellation, endpoint restoration and resource pressure.

## Small-model startup pair

Two guarded eager TP2 starts used the same local Qwen3.5 0.8B
checkpoint and pinned Qwen4 research image, with a fresh session-local
compiler cache on the first arm and that same cache retained on the
second. Prefix caching and general CPU weight offloading were disabled.
The runtime reported 18 GDN attention layers and six ROCm AITER unified
attention layers. Both starts produced identical token IDs, stop reason
and full returned top-five logprobs for the 16-token fixture.

| Measurement | First start | Second start |
|---|---:|---:|
| Shard resident before load | 0 bytes | 1,520,836,608 bytes (87.1%) |
| Model NVMe block-device reads through smoke | 1,533,702,144 bytes | 0 bytes |
| Docker start to HTTP startup | 84.56 s | 29.10 s |
| Loader's shard timer | 0.45 s | 0.17 s |
| Engine profile, cache creation and warmup | 41.01 s | 2.83 s |
| First completion wall time | 2.45 s | 0.55 s |

The block-device counts are system-wide. Neither the filesystem cache
nor compiler state was externally flushed or forced. The two conditions
changed together, and the startup gap cannot be attributed to either
cache in isolation. Only 0.28 seconds of the observed difference is
visible in the loader's shard timer. The bundled engine phase explains
38.18 seconds of the 55.45-second HTTP startup gap. The cold first arm
logged explicit Qwen GDN Triton warmup, but its bundled timer does not
separate profiling, allocations and compilation. Preserve this
surrogate for lifecycle checks and scope its coverage to observed
dispatch and the repeated smoke. Exact Qwen4 operation-descriptor
reproduction and independent numerical mechanism probes are still open.
[Startup pair and evidence](../../benchmarks/results/20261214-ie026-a14/surrogate-qwen35-startup-pair.json)

## Warm-weight artifact comparison

A second guarded TP2 pair changed only the artifact seed and order.
The first arm received private byte-verified copies of the AITER and
Triton namespaces from the earlier run. The second used a fresh empty
artifact root. Both mounted the same checkpoint and used the pinned
image on the same boot and PCI ranks. Other artifact namespaces were
fresh in both arms. The copy manifest listed 1,356 files. A separate
controlled corruption of a copied file was rejected by manifest
verification. This is a scoped same-image/same-host reuse result.

| Measurement | Retained AITER/Triton | Empty artifact root |
|---|---:|---:|
| Shard resident before startup | 87.042% | 87.057% |
| Device-wide model NVMe reads through smoke | 13.12 MB | 0 |
| Docker start to HTTP startup | 36.74 s | 83.33 s |
| Loader shard timer | 0.13 s | 0.13 s |
| Engine profile, cache creation and warmup | 2.84 s | 40.93 s |

The difference is 46.59 seconds from Docker start to HTTP startup,
including 38.09 seconds in the bundled engine stage. Both arms matched
tokens, top-five logprobs and finish reason. The retained arm was faster
despite slightly more model-device reads. The bracket does not separate
AITER from Triton or count individual cache hits, and only one order
was exercised. Cross-image, cross-driver and Qwen4 reuse have separate
invalidation and equivalence gates. Do not use surrogate binaries as a
seed for Qwen4.
[Warm-weight artifact A/B receipt](../../benchmarks/results/20261214-ie026-a14/surrogate-qwen35-artifact-ab.json)

## Qwen4 startup attribution and loader options

The installed base loader puts kernel weight post-processing after
weight loading and an allocator cleanup. The archived loader interval
cannot identify the time spent building prepared kernel weights. The
source-pinned [profiling stager](../../benchmarks/results/20261214-ie026-a14/stage_weight_startup_profile.py)
separates materialization/copy, transient cleanup and post-load
transforms. Each interval emits monotonic wall time, worker CPU time,
page faults and process-attributed storage reads. It does not synchronize
the GPU, so asynchronous transfer completion cannot be inferred from
the host timer. Results require matching outputs and a separately timed
plain startup. The stager passes syntax and source-drift checks on the
exact shipped loader.

Upstream documents mmap lazy loading, eager whole-file CPU loading and
filesystem-cache prefetch. Weight-load attribution under the current
loader is the first low-risk test. Eager whole-file staging can compete
with KV and Engram for scarce host memory. File prefetch needs measured
residency and I/O pressure so a shifted read does not look like a net
startup improvement.
[vLLM load configuration](https://docs.vllm.ai/en/latest/api/vllm/config/load/)

The installed rank-local sharded-state loader copies named tensors
directly to the initialized rank state. The base loader then still
calls process_weights_after_loading. A post-processed export requires
separate checks for layout changes, Quark repacking, Engram registration
and DFlash2 component loading before reuse. Test a small pinned export
before proposing Qwen4 use. CUDA IPC weight caching does not establish
an AMD implementation.
[vLLM sharded-state example](https://docs.vllm.ai/en/latest/examples/features/sharded_state/)

## Qwen4 resident policy switch

One guarded eager TP2 session ran the passive layer-28 GDN trace and
then activated the scoped layer-28 QKVZ intervention in a new observer
panel. Both panels independently matched their own prior
separate-lifecycle responses, logical packet records, decoder and
verifier arithmetic fingerprints, and all projection-family results.
Panel one emitted 264 projection records; panel two emitted 268,
including the four scoped layer-28 replay records. Changing request
identities and cache slots were scoped to the physical run. Both
rank acknowledgments preceded capture activation. The separate-run
raw solo-versus-peer logit mismatch was reproduced.

Whole-session wall time was 205.72 seconds including final restoration,
or 102.86 seconds per panel. Excluding the measured request and drain
waves gives about 78.4 lifecycle seconds per panel. The measured policy
transition between brackets was 0.11 seconds. The original experimental
endpoint passed health and streaming smoke and the lease was released.
This validates a hot change in a prepared eager observer with sealed
markers and no weight, graph, or engine configuration changes. It does
not qualify arbitrary live operator substitution.
[Timing and policy comparison receipt](../../benchmarks/results/20261214-ie026-a14/resident-eager-policy-switch.json)

## First live Qwen4 loader attribution

The opt-in, source-pinned startup profiler reproduced frozen wires,
logical packets, decoder boundaries and verifier arithmetic for both
resident observer policies. HTTP startup was 50.09 seconds versus
50.25 seconds for the earlier plain session. Filesystem cache and
host state were uncontrolled, so the 0.16-second difference is not
an overhead estimate. A separate host microbenchmark of 200 profiler
snapshots measured 4.92 microseconds median and 5.23 microseconds p95,
excluding logging overhead. The overlay does not synchronize workers
with the accelerator.

The first model spent 13.18 seconds per rank in the weight loader,
0.075 seconds releasing loader temporaries and 0.144 seconds in
post-load transforms. Drafter intervals were about 0.434, 0.082 and
0.002 seconds respectively. Process-attributed reads in the target
loader were 12.83 GB on rank 0 and 10.08 GB on rank 1. Each worker's
major faults and attributable reads are diagnostic and do not establish
total NVMe traffic, physical read duplication or GPU transfer time.
Rank timings overlap.

Header-only inspection reconciled all indexed tensors across 33
safetensors shards. Engram N-gram table tensors account for
40,960,917,504 bytes (38.15 GiB), spread across ten table-only shards
and one mixed shard. Other tensors total 25,373,857,272 bytes
(23.63 GiB) across the mixed and 22 remaining shards. These figures
represent checkpoint payload and do not imply that every non-Engram
tensor is brought into the language-only runtime. The installed loader
reported about 37.49 GiB available against a 61.79 GiB checkpoint.
Whole-checkpoint prefetch would read the disk-backed table as well.
A bounded range-level experiment should exclude those tensor ranges,
measure page residency before and after, include prefetch time in the
wall clock, and preserve a lazy fallback. There is little measured
post-load transform time to recover on this target.
[Profile receipt](../../benchmarks/results/20261214-ie026-a14/qwen4-live-weight-profile.json)
· [Checkpoint layout](../../benchmarks/results/20261214-ie026-a14/qwen4-checkpoint-weight-layout.json)

## Bounded selective prefetch

The [pilot helper](../../benchmarks/results/20261214-ie026-a14/prefetch_qwen4_weights.py)
excludes every shard that contains an Engram N-gram table tensor,
including the mixed shard. The experiment streamed 6 GiB of requested
reads at a 512 MiB/s pace in 12.00 seconds, concurrently with server
startup. It used an admitted NVMe checkpoint, an absolute byte cap and
an independent host-headroom check while retaining the regular lazy
loader. The cap covers userspace bytes, not Linux readahead. The
eligible file residency rose from 5.66 to 12.10 GB during that interval.
No Engram shard was passed to the prefetch reader.

Against the preceding same-profile unprefetched run, first-model
materialization and copy was 11.76 seconds versus 13.18 seconds per
rank. HTTP startup was 48.16 versus 50.09 seconds. The actual bracket
boundary moved by less than a second when measured from target launch
handoff, approximately 61.41 seconds versus 61.33 seconds in the
earlier profiled run. The two resident panels again matched their
separate-lifecycle arithmetic and response controls. The filesystem
cache start state of the comparison run was not captured at equivalent
granularity. This one arm does not establish a net experiment speedup
or justify issuing prefetch by default.
[Selective prefetch pilot receipt](../../benchmarks/results/20261214-ie026-a14/qwen4-selective-prefetch-pilot.json)

For the next numerical session, retain the validated resident gating
and return to the A12 checkpoint after layer 28. Grade the archived
control first, then add the later-exit observations under the exact
existing repair policy. Keep prepared-weight export and additional
prefetch tuning separate unless a controlled trial shows a larger
critical-path saving.

## Resident session used for new A12 work

A resident two-panel replay carried the archived layer-28 control first
and then activated a sealed alternate exit window, layers 28–30,
without changing operators or reloading Qwen4. Both panels were
independently graded and the later window localized the first remaining
difference to layer 29. The three-exit capture budget was unchanged.
[New numerical evidence](IE026_A08_INTEGRATION.md)

## Live resident rejection and closeout recovery

A guarded recovery test used the already archived passive and replay
profiles. The first resident panel reproduced all frozen wires,
36 logical packets, eight decoder frames, eight verifier frames,
and 264 projection records. The second panel used a separate negative
expectation that flipped only the archived off-before acceptance bit.
The actual second response still matched its clean archive. The driver
rejected the expectation before enabling packet capture, returned
nonzero, and entered the original endpoint restoration path. The
negative fixture and completed first-panel evidence stayed separate.

This test exercises an in-process failure on a healthy server.
An abrupt wrapper death needs its own coverage. The inherited wrapper
watchdog currently drops the shared lease descriptor, allowing a
gap between abrupt parent loss and the watchdog's recovery. A new
admission could enter that gap. Preserve ownership across the recovery
window and verify contention rejection and restoration under a bounded
fault before claiming process-death recovery.
[Recovery assessor](../../benchmarks/results/20261214-ie026-a14/assess_resident_recovery.py)

The run exited with the intended rejection status. The original
container image identity, HTTP health, completed streaming response
and lease release were independently verified. The restoration span
was 89.07 seconds, including stopping the research container.
[Live negative-control receipt](../../benchmarks/results/20261214-ie026-a14/resident-wire-rejection-recovery.json)

### Orphan recovery retains exclusive ownership

A bounded live fault test used a healthy eager research endpoint with
no active panel. It killed only its own wrapper at the post-smoke
fault gate. The lease-retaining watchdog identified the missing
process, rejected a competing acquisition during recovery, stopped
the research container, and restored the exact original experimental
image. The guardian's 125 receipt recorded interrupted execution.
The restored endpoint independently passed HTTP health and a complete
streaming response, and the lease was reacquirable afterward.
Restoration took 88.63 seconds after orphan detection. A CPU fault
fixture also checks live process identity and lease ownership through
recovery. The test did not inject a host reboot, Docker daemon failure,
or in-flight request cancellation.
[Live orphan-recovery receipt](../../benchmarks/results/20261214-ie026-a14/resident-wrapper-death-recovery.json)
· [Pinned wrapper stager](../../benchmarks/results/20261214-ie026-a14/stage_recovery_wrapper.py)

## Qwen4 fresh and retained compiler artifacts

A matched pair used the same eager TP2 Qwen4 AMD MXFP4, FP8 KV and
DFlash2 profile, same checkpoint, image and archived replay controls.
The fresh arm started with a new cache root and produced a valid
panel. Its post-panel artifact manifest initially failed because the
nonprivileged checksum process could not read two container-owned
model-info files. The wrapper restored the original endpoint. The
retained arm then used a private copy of the stopped container's
artifacts, verified by the authorized read path, with no permission
changes or cache writes to the original production/experimental
cache root. Because an endpoint restoration intervened, the trial
does not measure a direct arm-to-arm transition.

| Measurement | Fresh artifacts | Retained artifacts |
|---|---:|---:|
| Whole-shard filesystem residency before start | 7.76% | 7.61% |
| Model-device reads through admission, device-wide | 21.44 GB | 21.60 GB |
| Docker start to HTTP startup | 110.47 s | 42.73 s |
| Launch handoff to bracket | 131.86 s | 56.23 s |
| Target weight loader timer | 13.15 s | 13.85 s |
| Engine profiling, KV creation and warmup | 51.27 s | 4.40 s |

The 1,881-file retained set occupied about 83.4 MB of apparent size.
Both arms passed the same frozen requests, both ranks' logical
packet and decoder receipts, and the equivalent projection and
verifier arithmetic checks. The start order was fresh then retained;
the low and closely matched whole-shard residency and device-wide
read totals make a purely weight-cache explanation unlikely. This
does not isolate the contribution of individual compilation
namespaces or qualify sharing across driver, image, model, or graph
configuration changes. Reuse the same sealed research stack and
verified artifact identity. Rebuild into an empty cache when the
identity changes or the artifact check fails.

[Machine-readable paired receipt](../../benchmarks/results/20261214-ie026-a14/qwen4-fresh-retained-cache.json).

### Known GDN beta precision mechanism at a surrogate geometry

The isolated Qwen3.5 0.8B TP2 descriptor (eight value and key heads per rank,
head dimension 128) discriminated the established rounded- versus
unrounded-beta references on two synthetic seeds. The installed native
packed operator matched the unrounded reference bitwise for both BF16
outputs, with approximately 7.4e-8 relative L2 in the FP32 next state.
Rounded-beta next-state error was about 1.79e-3. An initial assertion
expecting the rounded path failed. The repeat retained both independent
references and measured the actual operator behavior. This qualifies the
fixture as a discriminator at this geometry and rejects it as a reproduction
of the rounded native route. The probe launched no model and used one
physical ai-deploy R9700. Full-model GDN equivalence and Qwen4 speculative
parity are outside this surrogate evidence.

[Operator result](../../benchmarks/results/20261214-ie026-a14/surrogate-qwen35-gdn-beta.json)

## Reuse and execution boundaries

The [resident driver](../../benchmarks/results/20261214-ie026-a14/run_resident_panels.py)
takes one archived path for the first panel, `--second-predecessor` for
the second, and repeated `--extra-predecessor` arguments for the third
and fourth. Use a separate observer directory per panel containing only
its verified controls. Preserve the archived rank checks and three
off/on/off wires. The monotonic timing identity advances only when the
endpoint is quiescent and both ranks have drained the preceding capture.
This is a bounded direct execution interface. It has no queue, persistent
worker manager, or automatic authorization.

Use the [lease-retaining watchdog](../../benchmarks/results/20261214-ie026-a14/research_session_watchdog.sh)
from the sealed wrapper. Keep the original experimental endpoint
identity, an independent health and streaming check, and expiry recovery
under the same exclusive lease. The scoped eager observer policy and
predeclared diagnostic window can change at a drained panel boundary.
Changing the model, quantization, loaded code, TP placement, graph shape,
or allocation requires a separate launch and its own correctness controls.
No dynamic module registration, allocator reuse across engines, or
partial graph recapture was qualified.

The [cache runner](../../benchmarks/results/20261214-ie026-a14/run_qwen4_cache_pair.sh)
uses a private artifact root. Retention checks an exact inventory and
rejects modified, missing, extra, or symlinked entries. The identity is
restricted to the same boot, kernel, ordered PCI devices, immutable
image, startup arguments, mounted source fingerprints, and previously
verified checkpoint paths with config digests and file metadata. This
does not replace checkpoint admission or establish safe use across hosts,
reboots, or library builds. The two archived Qwen4 startup arms produced
the same identity in a read-only check. On rejection, preserve the
failed evidence and use a new empty namespace for a separate guarded
fresh start. Never repair a manifest to make unknown artifacts admissible.

| Evidence tier | Established coverage | Applicability limits |
|---|---|---|
| CPU oracle | Independent rounded and unrounded GDN beta references, rank observer state, artifact invalidation and lease/recovery controls | CPU does not verify gfx1201 hardware dispatch |
| Isolated operator | Native packed GDN matched the unrounded reference under the actual 0.8B TP2 geometry. The synthetic fixture detects the rounded-beta alternative | No held-out model token sequence, installed speculative verifier, convolution, or full attention was qualified by this probe |
| Qwen3.5 0.8B | Eager TP2 lifecycle, kernel startup, cold/warm comparison, and identical fixed response including returned logprobs | GDN and attention dispatch observed. No Qwen4 projection geometry, HyperConnections, Engram, MXFP4, DFlash2, or full cache parity claim |
| Qwen3.8 | Reusable frozen case and independent recurrence methodology in the existing assurance harness | This A14 campaign did not reopen full Qwen3.8 qualification |
| Qwen4 | Authentic archived TP2 MXFP4/FP8 KV/DFlash2 wires and packet, decoder, verifier, and projection evidence | Raw known stock solo/peer differences remain in the archive. No new numerical repair or serving promotion |

The 0.8B surrogate shortens lifecycle development and gives an
independent mechanism discriminator. A 2B/4B checkpoint would add
operational cost without establishing the missing descriptor match.
Use isolated authentic operation fixtures when the descriptor matters,
then require the full Qwen4 bracket for engine-level equivalence.

## Integrated four-panel result and A14 closeout

One exclusive guarded eager TP2 session ran passive, scoped replay,
passive, scoped replay. All four passed their separate-lifecycle
archives. Each reproduced three wires, 36 logical packet records,
eight decoder and eight verifier records. The passive panels each
matched 264 projection records and the replay panels each matched
268. Two passive-to-replay transitions and one replay-to-passive
transition passed. No new numerical
site was instrumented. The 0.10-second transitions included idle
checks and rank acknowledgments. Per-bracket request and drain work
remained about 25 seconds.

| Observed regime | Whole session | Valid brackets | Wall per bracket | Lifecycle per bracket, excluding request/drain |
|---|---:|---:|---:|---:|
| A13 representative separate lifecycle | 181 s | 1 | 181 s | about 156 s |
| A14 two resident policies | 205.72 s | 2 | 102.86 s | 78.44 s |
| A14 four resident panels with retained artifacts | 250.25 s | 4 | 62.56 s | 37.86 s |

The four-panel run yielded 57.54 validated brackets per observed
session hour versus about 19.9 at the A13 reference rate. This is
one physical four-panel session with alternating repeat controls
and a single archived baseline. It is research evidence throughput
and includes one restoration. It does not establish production TPS
or a throughput distribution. The directional 45-second lifecycle
target was reached when request/drain is excluded. End-to-end wall
per bracket was above 45 seconds, and the 30-second lifecycle target
was also above the measured rate. No control was removed.

The exclusive lease covered 5.26 seconds stopping the original
container, 56.41 seconds from target launch to the first bracket,
99.24 seconds of panel execution, 6.06 seconds moving from end of
panels through target stop, and 83.28 seconds for original endpoint
restoration. Restoration is the largest remaining fixed cost.
The exact original image passed health and a completed streaming
inference with one finish event. The target stopped and the
experimental lease was available independently after exit 0.

Eighteen five-second samples during the request window reported
17,054 MB maximum sampled VRAM per GPU, activity maxima of 77%/78%,
approximately 33.8% host CPU busy and 0.68% I/O wait. Device-wide
model NVMe reads were about 1.26 GB and scratch NVMe reads about
3.52 MB during that window. The sampled swap-free delta was zero.
The complete watchdog window saw a minimum of about 43.1 GiB
available host RAM and maximum 1.56% memory-full PSI average over
10 seconds. These are snapshots and system-wide counters. The
baseline lacks the same sampler, so no physical peak reduction or
per-process savings is inferred.

[Four-panel timing, resource and correctness receipts](../../benchmarks/results/20261214-ie026-a14/resident-eager-four-panels.json)
· [Receipt summarizer](../../benchmarks/results/20261214-ie026-a14/summarize_resident_session.py)

### Residual costs and disposition

- **Restore and admission are required at session boundaries.**
  Restarting the original container accounts for 83.28 seconds in
  the final run. The archived original profile attributes about
  47 seconds to rank model load and about 9.6 seconds to its
  bundled engine phase. A14 retains the original launch and smoke
  contract. Co-residency of the original and Qwen4 research runtimes
  was neither budgeted nor qualified. Amortization is the measured
  route. At four panels, cutting the observed 37.86-second lifecycle
  to 30 seconds would require removing about 31.4 seconds of shared
  overhead or qualifying a longer resident session.
- **The remaining target loader is mainly materialization and copy.**
  Its source-pinned probe measured 13.18 seconds per rank with just
  0.144 seconds of subsequent weight transformations. Exact DMA
  completion and deserialization are not disaggregated. A prepared
  rank-local format would only justify further investment if it also
  eliminates measured I/O/packing on the critical path. Mmap is
  already available and 6 GiB selective prefetch saved under a
  second to the first qualified bracket. Keep the lazy loader.
- **Retaining artifacts saves initialization work.** The cold/warm
  comparison saves 67.74 seconds to HTTP and 75.63 seconds to the
  bracket, alongside 46.87 seconds less in engine profiling,
  KV allocation and warmup. The counter does not resolve individual
  cache hits, simultaneous initialization, host/device transfer
  completion or allocator subphases. Graph capture was disabled in
  the measured eager path. Existing evidence supports immutable
  artifact reuse, not an implementation of cross-engine state
  retention or selective graph recapture.
- **Post-smoke and correctness work remain visible.** The measured
  final session spent 4.45 seconds from target smoke completion to
  the first bracket and 99.24 seconds executing the four panels.
  Full frozen witnesses, drains, rank agreement and final inference
  probes are required. Hot transitions alone are already around
  one tenth of a second. A broader speedup cannot come from dropping
  a witness.
- **Future orchestration can consume the existing inputs and receipts.**
  Key compatible work by immutable image/model/device identity,
  plan sealed observer policies, log each separate bracket, and require
  the verified final restoration disposition. Preserve restart
  boundaries for unsupported configuration changes. No persistent
  orchestration was added in A14.

The exclusive A14 directive supersedes the earlier note about
returning to numerical discovery. A12 is retained at the original
layer-29 checkpoint and requires explicit subsequent authorization.
