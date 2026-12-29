# Muse IQ4R V4 concurrent inference on gfx1201

Use the refreshed IQ4R DFlash2 Vision file. The model includes the drafter.
Keep the pinned 2.14.0 / ABI 54 tree, INT8 KV, exact wire, 15 proposals,
short-from 3 and the private auto architecture. The earlier speed binaries
are controls. They can change answers with batching. Never mix their libraries
with this build. A reproducibility pool has one fixed TP count and card order.

## Rebuild in an empty directory

Use the [kit build instructions](README.md), substituting the following for
the preparation step. Repeat for each topology with separate output directories.

```sh
python3 "$kit/prepare_concurrency.py" "$checkout" "$OUT" --tp 2
```

Use a fresh core and rebuild **all four** IQR HIP compilation units, the rows
catalogue, the grouped vocabulary plugin and auto.so. The numerical overlay
belongs only to this standalone Muse build. Do not make it the general
Radeon kernel library or reuse its scheduler for unrelated architectures.
Keep the original performance home and the previous service config for rollback.
Rebuilt binaries may have different hashes. Preserve the measured pins and
repeat qualification before selecting a new build.

1. The [invariance overlay](INVARIANCE.md) keeps decode and prefill separate.
   It constrains verify width, reduction order and the packed head.
2. The admission patch lets fresh, complete text prompts share a prefill
   when they stay above 64 rows and below the checkpoint interval. It keeps
   the first prompt alone if it is a restore, a chunk, media or an embedding.
   It reserves room for the scheduler's next share. Without the short-row
   guard a short prompt could switch reduction paths just because a peer
   arrived. A token-only test missed this case.
3. TP2 also supports a fused exact peer reduction, residual, RMS normalization
   and group-128 Hadamard quantization. Require 6656 hidden channels, BF16
   and up to 64 rows. Keep both BF16 round trips and the group-256 path.
   The optional declaration leaves the ordinary chain available. Check
   dispatch with profile-ops in a separate diagnostic run. The timer adds
   synchronization and must stay off for throughput. Look for
   ar_rmsnorm_post_had_quant_i8g with group=128 and world_size=2.

## Release checks

Build the Muse graph test and r4d_selftest with the pinned SDK. On the two
assigned gfx1201 cards with peer access, run both cases. A skip is inconclusive.

```sh
r4d_selftest "$home/kernels/libr4d.so" --case ar_rmsnorm_post_had_quant_iqr128
r4d_selftest "$home/kernels/libr4d.so" --case ar_rmsnorm_post_had_quant_iq8r
```

Use the authenticated loopback and pinned tokenizer described in the kit.
For each GPU count, start a fresh server per panel and mode. The text config
is the matching profile.json config with the concurrency binary pins.
Set num-speculative-tokens to 0 for off and keep 15 for auto.
Save stderr and stdout of each server in server.log and its client JSONL
in results in a private directory named PREFIX + PANEL + MODE, for
example twofanoff. Use the same model and inputs for every mode.

| Panel | Client invocation after python3 |
|---|---|
| s | client.py muse 1,512,128,21 1,512,128,22 2,512,128,21 4,512,128,21 8,512,128,21 16,512,128,21 32,512,128,21 32,512,128,22 |
| e | boundary.py |
| segments | segment_gate.py |
| window | window_gate.py |
| continuations, heldout, wide, fan | client.py muse PANEL |

Run `python3 verify_capture.py CAPTURE_PARENT PREFIX`. This requires both
within-mode and cross-mode greedy agreement and physical C32 on both wide
panels. Compare all reported top-five IDs and scores at every probed step.
Streaming checks compare complete output digests, even for unique requests.
The old stream_gate.py comparison permits historical control drift. Use
`stream_gate.py --paired TARGET DRAFT` for a release comparison.

Use [natural task checks](tasks/README.md) independently. Only use synthetic
test cases. Save prompt and output hashes, timing, active count and error counts.
For the long test, use an empty private directory and
`python3 long_agents.py DIRECTORY` on TP2 with 262144 context, 24 slots,
4096 batched tokens, prefix-cache-mib 6144, 40 tip-only checkpoint slots,
KV streaming on and media off. It submits 16 distinct synthetic histories.
A cold run can take tens of minutes. Keep this separate from live clients
and the two-alias deployment. The harness checks generated and prompt lengths.
It is a capacity test and does not measure long-context recall.

The optional `--ladder` argument instead uses one session, KV streaming off
and a 1048576 ceiling. It appends the same synthetic history up to each
power-of-two checkpoint from 32K through 1M after an initial 8K screen.
Each request leaves 512 positions free before generating 128 tokens.
A second identical submission must match every emitted token. Later rungs
can reuse prefixes. Do not call them independent cold loads.

Run `python3 check_long.py DIRECTORY` after capture. Every shorter wave must
match its corresponding C16 requests by payload digest and all 3840 emitted
IDs. Pass `--ladder` for the seven exact replay checks on a ladder directory.
The checker reports the first differing token offset and rejects missing,
truncated or mismatched inputs. Keep both raw traces for diagnosis.

## Long attention in the concurrent build

Rebuild the full H128 GQA16 translation unit with the supplied patch.
Keep the original prefill and drafter paths. TP1 retains the single fold for
windowed attention. TP2 also uses the row-relative window below. Only the full GQA16 decode path splits at fixed absolute KV positions.
For the tested 16-token tiles use the larger of 256 tiles and the declared
context divided by 1024 rounded up. That gives 4096-token segments through
256K and 16384-token segments at 1M. The block table bounds the number
launched. It must never move the boundaries. Declare scratch for up to
64 segments. The merge reads only live segments for each causal row.

Keep the decode and combine symbols private to this translation unit. A
shared template lacks the ratio in its name and can dispatch a combine
with the wrong segment count. Rebuilding just the partition producer
or removing symbol isolation can corrupt the second token. Check the
128K profile with `segment_gate.py` in place of `boundary.py` on fresh
target and auto servers. Run `python3 segment_gate.py OFF/results AUTO/results`.
Compare all 32 rows with top-five scores. The eight lengths straddle KV
page and segment boundaries, first alone and then in three orders.

For the long first-flip probe, use the 256K configuration above on a new
server per mode. Run `python3 long_scores.py DIRECTORY` under the same
client environment. Capture stdout and compare the complete JSON between
target and draft. Sample seven (zero based) uses the same 258304-token
branch as the sustained panel. Compare positions only up to the first
changed token when analyzing another build. A change of segment size
changes the floating-point reduction order. Pin the model, binary,
topology and configured maximum context for reproducibility. Drain old
sessions when upgrading and never share KV across builds.


## TP2 sliding-window decode

The [window overlay](window-attention.patch) applies only to the separate
TP2 Muse kit. Recompile the H128 GQA16 **windowed** HIP unit too. Its launch
requires a 2048-token window, 16-token pages and at most 16 query rows per
sequence. Keep linear verification. The full-attention grid stays unchanged.

Radiance can drop whole pages at the front of a sliding cache. Index zero
can represent different absolute positions at the same token in a restored
or speculative request. Partitioning every fourth page from index zero
therefore changes reduction order. Instead, start each query at the first
page its own mask can see and reduce in four-page groups (64 tokens).
There are at most two such starting pages in a 16-row verification. The
second grid exits when unnecessary. Only the owner of each row writes its
partials. The merge counts through that row's causal end, skipping any
later segments. Even at the worst first-page offset, 33 partials suffice.
Use private kernel names and the same vector merge at every launch width.

Keep the **window** panel in the release gate. The first prototype passed
token checks but changed top-five scores on histories of 2170 and 2303
tokens. Run the eight histories alone and in three mixed orders, with a
fresh server per mode. Compare all 32 target/draft traces with
`python3 window_gate.py OFF/results AUTO/results`. Preserve both traces on
failure. The [C1 results](../../benchmarks/results/20261229-muse-c1/README.md)
separate changes in draft acceptance from cost per block. Change the entire
TP2 kit or roll it back together and start with an empty KV cache.
