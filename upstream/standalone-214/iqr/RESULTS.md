# Standalone IQR conversion measurements

These are conversion wall times, independent of inference speed. No final
artifact, KLD result or speculative decoding measurement is inferred from a
partial conversion. Use the [reproduction kit](README.md) and
[raw run summaries](evidence.json).

## Experiment

Two gfx1201 Radeon AI PRO R9700s, exclusive lease. Standalone 2.14.0,
ABI 54, stock runtime image ID
`sha256:4ffffc0fc6415aedb17a276ee1eb28c2e49bb73b7756714040c02ae59ef571b2`.
Built against the matching OpenBLAS with the gfx1201 HIP target.
Container limited to 10 CPU equivalents and 32 GiB host memory with no
additional swap. Six OpenMP threads, four OpenBLAS threads, LAPACK enabled,
1 MiB large-weight cutoff. Pinned staging and per-weight sync remain enabled.
The direct timers include device admission and container launch. Native
weight times are integer seconds. Peak memory observations use cgroup
memory.peak and whole-device VRAM samples approximately every two seconds.
These include file cache and driver overhead respectively. Sampling can miss
transients.

The input was the real Muse Glimmer 1.5 BF16 checkpoint view, with previously
collected activation Grams. Source and calibration tree digests from family.py
were `6bdfbac348929f185eb642d3efb7acb2972da546475f02f31a420f702f4699eb`
and `78a2c8a31146281f86eeea6e57d62bd0af81da511e5d5b5acb3f19b3dd79c606`.
The first two blocks include 14 projections and nine passthrough entries.
The 4-bit and 3-bit probes both keep the dynamic attention output at five
bits. Exclude vocabulary matrices and vision. The first 3-bit runs reuse the same
stock 4-bit donor for 11 entries and encode 12 changed weights. The supplied
script uses each build's own matching donor. The split3 screen used the
tuned donor, which matched stock outside of its compile date.

## Native reuse and the family cache

* A 4-bit native reuse-only copy of all 23 entries took 2.068 s. Both RAD2
  files have the same unmodified SHA-256.
* The family smoke test retained layer 0 Q, K and V and three passthrough
  entries. Start with the first five lines of donor4.recipe. Make A unchanged,
  B with K codes=u3, C with V codes=u3, D with both K and V codes=u3. Preserve
  the original gain and other parameters. Defer blocks 1–51, vision, embedding,
  head, `blk.*.ffn*`, `blk.*.attn_gate.*` and `blk.*.attn_output.*`.
  A/B/C took 31.756 and 31.761 s together. D with native multi-donor reuse-only took
  1.915 and 1.885 s compared with 20.703 s fresh. Direct byte comparison passed.
  A subsequent warm lookup of all four paths took 0.047 s without copying
  model data. These times exclude initial indexing. First SHA pass using
  one reader took 103 s across the complete source, runtime and calibration
  trees. Use CPU preflight before the GPU reservation. This is a reuse win
  only when donors or multiple related builds are needed.
* A deliberately separate compatibility check accepted 573 entries from
  an older BF16 conversion through the stock matcher. Nine of the first
  14 fresh projection payloads disagreed. The cause and quality impact are
  unresolved. Native matching alone cannot certify source or calibration
  identity. Do not mix old donors into a new cache.

## Two-block screen

| Run | Setting | Wall seconds |
|---|---|---:|
| base4, r2s0 | Stock, two workers | 147.96, 147.02 |
| alias4 | Shared factors only | 144.16 |
| lanes4 | Four workers, shared factors | 114.04 |
| lanes6, r6s0 | Six workers, shared factors | 100.96, 100.96 |
| r6s16 | Six workers, split at 16 runs | 103.77 |
| r6s96, check96 | Six workers, split at 96 runs | 86.94, 89.94 |
| wide4 | Six workers, widest first per seven jobs, split at 32 | 99.77 |
| stock3 | Stock, 4-bit donor | 132.96 |
| alias3 | Shared factors only, 4-bit donor | 127.12 |
| fast3 | Six workers, shared factors, 4-bit donor | 85.94 |
| split3 | Six workers, split at 96, tuned 4-bit donor | 97.00 |

Stock splits at 32 runs. The split and wide trials also share factors.
The initial base4 time was captured directly before logging the other runs
in the timing ledger. Some initial trials overlapped CPU-side indexing or
builds. In particular, treat small differences between the early screens
as inconclusive. Only the first short timing at 96 overlapped converter
compilation. These samples do not define confidence intervals.

The use of six independent jobs allows CPU preparation of later projections
during GPU work. With 96 as the split threshold, more projections stay
whole on one card, avoiding duplicate factor uploads for those projections.
The split threshold operates on independent runs after selecting the trellis
geometry. It does not change precision. The final converter restricts extra
workers to journalled GPTQ trellis conversions. The initial lane sweep used
a less restrictive experimental switch on the same eligible jobs.

Starting the widest factor earlier in groups of seven did not justify extra
reordering. Leave that out. A separate persistent factor store would save
some CPU work, but one 19,968-wide FP32 factor alone is about 1.49 GiB,
or about 77 GiB for 52 such matrices. Current runs overlap substantial
preparation with encoding. Avoid the extra cache, lifetime and precision
contracts without evidence of comparable exposed stalls.

## Longer validation

Blocks 0 through 3 cover both sliding and full attention. Stock wrote 45
entries in 298.02 seconds including admission. The tuned build took 188.02
seconds (1.59× throughput, 36.9% less wall time). All 28 quantized projections
and 17 passthrough entries matched, including layout and metadata except
the compiler date. Shared preparation logged 16 factor builds and 12 hits.
Observed peak cgroup usage rose from 16.6 to 22.5 GiB. This is a single matched
pair with the original 32 GiB limit. It does not establish the full-checkpoint
peak, particularly if several very wide jobs become adjacent after reuse.
Use a smaller queue or stock on a constrained host.

## Selection

For these dual-card Muse donors, use six workers and shared factors. For
four-bit, raise the threshold to 96. For three-bit, keep the native threshold
of 32. The 96 test stayed ahead of stock but lost to 32 at three bits.
These settings are hints for the measured geometries. Recheck the threshold
before extrapolating to other bit widths or MoE tensors. No two-bit speedup
is claimed. The broader Muse source comparison and any changes to serving
are separate work.
