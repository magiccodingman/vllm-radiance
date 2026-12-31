# Returning agents on Muse Glimmer

A tool turn usually appends a small tail to a long prefix. Measure how quickly
a worker gets back to work, including queueing, checkpoint restore, prefill
and generation. Keep this separate from BetterBench C1 and saturated decode.

## Private replay

Use the [numerical TP2 kit](CONCURRENCY.md), refreshed IQ4R DFlash2 Vision
file, exact TP wire, INT8 KV, adaptive width 15, tip-only retention, 40
snapshot slots, exact resume, no vision patches and a fresh private server
per arm. Bind to authenticated loopback on port 19883. Export RAD_TRIAL_KEY
and RAD_TOKENIZER_ROOT in the benchmark environment as in long_agents.py.
Keep GPU order, model, template, CPU allocation, context limit and test
histories fixed across comparisons. Stop on server errors or preemptions
that prevent the requested concurrency and label those runs explicitly.

Run from this directory with httpx and tokenizers. Use separate empty
directories. The control files must remain available to every candidate.

```sh
mkdir control candidate
python3 warm_agents.py control 32 8 3
# Restart on the same devices with the candidate settings.
python3 warm_agents.py candidate 32 8 3 control
python3 warm_scores.py 32 3 control candidate
```

The arguments are output directory, sessions, nominal history in Ki tokens,
warm waves and optional control directory. A zero size selects a mixed
ladder of 12 x 8K, 8 x 32K, 6 x 64K, 4 x 128K and 2 x 252K for 32 sessions.
Use one or two warm waves on this ladder and check the largest requested
length against the server limit. Set WARM_STAGGER=0.18 on both arms for
180 ms between submissions in each return wave. Use fewer active server
slots than client sessions to exercise waiting and host restoration.

Each synthetic history starts with a distinct project number. Initial lengths
vary by up to 3,135 tokens for nonzero sizes. Generate 32 greedy IDs cold,
append the control reply and a synthetic tool update of 220-1,945 tokens,
then force 156 output IDs per return. The next wave uses the control reply
even after a mismatch. These are synchronized waves with optional offsets,
not a trace of live agents or a measure of task quality. The sizes are
informed by aggregate usage statistics. No original conversations are needed.

Use wall time summed over return waves. Include request serialization and
stream completion, exclude cold setup and between-wave fixture construction.
First-token times start at submission. For simultaneous requests all clients
share the release clock. Report pooled median and nearest-rank p95. The gap
metric is p95 across each request's longest interval between streamed token
arrivals. A full miss has zero cached prompt tokens. Prompt minus cached
includes both new tokens and recomputation. A hit can still redo work.
Use independent raw ID comparison. The control's own match field is
tautological. Any changed prompt invalidates the comparison.

For score checks run resume_gate.py on a fresh server per arm, redirect
stdout to a private capture, then run it with two capture paths. It compares
all top-five traces and emitted IDs at the short-row transition across solo,
mixed and reordered calls. Keep the existing release gates as well.

For the full capacity test only, use `32 255 1` with zero stagger. This
selects 32 distinct 261,120-token prompts, each followed by its initial
32-token response and a 591-token tool update before the 156-token turn.

## Default TP2 profile

On the refreshed IQ4R V4 with two R9700s, the resolver selects the [G32 returning bundle](g32/LOCKIN.md)
by default (including `--route auto`) for text or disk vision with 32 GiB
available host RAM. Explicit `--route returning` requires that envelope.
Select `--route cold` and the concurrency core for large one-shot prompts.
The standard core also applies for RAM or VRAM vision placement and for
hosts with less or unknown available memory. The wrong core fails verification. The G32 asset set also supports the screened IQR variants. TP1, Qwen4 and vLLM are unchanged.
Preserve the prior binary and configuration as a pair.

1. Follow [the numerical build](CONCURRENCY.md), adding `--returning` to
   prepare_concurrency.py with `--tp 2`. This applies returning.patch to the
   private scheduler. Use a separate output and asset directory. For the original INT8-only core also pass `--no-muse-g32`. Default returning builds require the [matched G32 plugins](g32/assets.json). The launcher checks
   [the additional pins](returning.json). Rebuilt binaries with different
   hashes require independent qualification before updating pins.
2. Check free host RAM and the container limit independently. The measured
   fleet used a 36 GiB no-swap container for testing. Use at least 40 GiB
   for deployment and preserve the 8 GiB host floor. The resolver requires
   32 GiB available before launch. Do not allocate this amount per model.
3. Render a preview with the named model. A bundle requires the actual
   model path and verified assets. Use private authenticated serving and
   the existing [vision guidance](STARTUP.md). Recheck both vision towers
   when adding a secondary model. No alias receives another alias's cache.

```sh
python tools/performance.py --model muse-int4-iq4r-v4 --route returning
python tools/performance.py --model "$VISION_RAD" --route returning \
    --assets "$RETURNING_ASSETS" --experimental --format bundle
```

Use 1,024 batched tokens, 12,288 MiB of CPU prefix cache, 40 checkpoint
slots, tip-only retention, maximum model length 262,144 and 32 slots.
Keep exact prefix resume and the block drafter. Vision weights load from
disk. In the measured fleet the second model uses 4,096 batched tokens,
1,024 MiB and eight checkpoints. The server limits both together to 32
requests. To roll back, drain both aliases and switch to the previous
4,096-token binary/config pair with empty caches.

## Why the guard is necessary

Our IQR prefill uses a different reduction for 64 rows or fewer. Moving
the final split can turn a wide tail into a narrow tail. For example, a
7,209-token prompt ends in 3,113 rows with a 4,096-token budget and just
41 rows at 1,024. In this case the returning scheduler moves 128 rows
from the penultimate step into the last one. The resulting 169 rows stay
wide. It also avoids publishing a checkpoint within the final 64 rows
when the original tail was wide. Long prefixes remain on the exact grid.
A truly short original tail stays short. This is scoped to the private
1,024-row windowed profile. It does not enable nearest resume, TP1 reply
snapshots or active KV streaming.

Separately, a queue of final chunks could let one prompt follow another
without serving a decode step. The candidate grants a single step between
queued restored tails if another request is decoding. Its trigger requires
a nonzero context, one prefill entry producing a token, and waiting work.
The original interleave remains in charge of continuing chunks.

See [the measurements](../../benchmarks/results/20261229-muse-warm/README.md)
for hardware scope, tradeoffs and negative results. Treat these as greedy
checks within a test panel, never a universal numerical guarantee.

## Reusing synthetic KV on NVMe

For repeat runs of the **same** warm benchmark, use a separate private
server with `prefix-cache-save: /benchcache/state.kv` under the model.
Mount only a fresh mode-0700 directory on local NVMe there, writable
by the serving UID. Verify the mount with `findmnt -T`, capacity and free
RAM before launch. Leave production and the cold control unseeded.

Pin the launch before serving. Hash a stable manifest of the model,
template, tokenizer, core, plugins, image, GPU order, exact configuration
and fixtures. Export the 64-character SHA-256 as WARM_PIN. Compare that
manifest **before** staging any restore. The harness additionally checks
prompt IDs. Do not seed across builds, profiles or changes in arithmetic.

```sh
mkdir first restart
WARM_NVME="$PRIVATE_NVME_DIR" WARM_SEED=save python3 warm_agents.py first 2 32 1
# Stop the private server and retain seed.kv. See below.
# Restart from a private, verified disposable copy of the saved file.
WARM_SEED=restore python3 warm_agents.py restart 2 32 1 first
```

Save mode calls the authenticated loopback admin endpoint after the
initial replies. The driver renames state.kv to seed.kv on
the host mount immediately after the save. Hash seed.kv
and preserve its owner and private permissions. The shutdown file also
includes later turns and is unsuitable as the original seed. Before
each restart check the staged copy against the saved digest. The native
loader consumes that copy and may fall back to cold prefill. Confirm the
load in the server log. Restore mode skips priming and fails on a changed
input, a different or missing hit boundary, or changed output IDs. Time
staging, load, and the return separately. Keep capacity and eviction tests
live. Only host-backed chains with usable checkpoints can be restored.

For the separate opt-in fractional 4-bit global KV build, see the [Muse G32 experiment](g32/README.md). Production selection is unchanged.
