# Returning tool turns on two R9700s

[Reproduce](../../../upstream/standalone-214/WARM.md) · [Timing, digests and rejected arms](results.json) · [Paired numerical results](qualification.json)

Refreshed Muse Glimmer 1.5 30B INT4 QAD IQ4R V4 DFlash2 Vision, Radiance
2.14 ABI 54, two gfx1201 cards in TP2. Exact wire and resume, INT8 KV,
15 proposals, adaptive short-from 3, fixed depth, token verification, coupling
and hybrid disabled, 40 tip-only checkpoint slots, streaming KV off.
Four host cores and 36 GiB container with no extra swap. Cold setup includes
32 generated tokens per history. Every warm turn generates 156 forced greedy
tokens. TPS counts all generated tokens over all timed warm waves. p95
uses nearest rank over requests, in seconds. Gap is the longest pause
between streamed tokens in each request. Each arm is one run with multiple
waves. No statistical confidence interval or sampled-decoding claim.

| Panel | Submitted / active limit | Warm turns | TPS before / after | Turns/min | p95 first token | p95 gap |
|---|---:|---:|---:|---:|---:|---:|
| Short burst | 32 / 32 | 96 | 152.0 / 232.1 | 58 / 89 | 28.70 / 17.42 | 18.38 / 0.36 |
| Staggered 24K | 12 / 32 | 24 | 125.9 / 200.3 | 48 / 77 | 12.14 / 5.61 | 7.70 / 0.38 |
| Capacity pressure | 24 / 8 | 48 | 91.0 / 213.6 | 35 / 82 | 37.12 / 15.07 | 3.82 / 0.34 |
| Mixed fleet | 32 / 32 | 64 | 109.7 / 164.7 | 42 / 63 | 52.99 / 22.62 | 19.71 / 0.88 |

All 232 paired returns matched, as did all initial replies. The panels
share some tasks. These counts describe comparisons, not independent
samples. The fleet used the regular alias while both models were loaded.
The mixed candidate reached 29 simultaneously running requests in the
samples. A separate numerical panel reached physical 32-way execution.
No inference about 32 simultaneous full-context decoders follows from
submitting a burst of 32.

## Reading the captures

In results.json, each pins array contains SHA-256 values for the packed
head, executable, private YAML, architecture and RDNA4 kernel library in
that order. Turn digests combine input payload hashes and generated token
arrays in client order. Forks record wave, session and first differing
token, zero based. Null means the control itself. Client timing and
independent server counters are separate. For wmctl use the independent
active-model samples. The original monitor overwrote counters with
those of the idle alias. Its independent monitor started during cold
setup and covered both full warm waves. The harness now filters by model.

* **screen** runs 32 8 3, no stagger, 6 GiB host cache, one text model.
  wa4096 is the control. wa2048, wa1024 and wa512 change only the batched
  token budget. wa2048off disables speculation. The 512 and 1,024 arms
  changed eight and three returns respectively. All eleven forks had
  final chunks of 64 rows or fewer. The 2,048 arm passed here but
  changed a reply at 22,530 tokens in the offset test and two under
  pressure. Reject all three raw settings.
* **Ablations** use the same screen. wg1024 adds the split guard and
  reaches 239.5 TPS. wfair adds restore interleaving alone to wa2048
  and reaches 203.0 TPS. wboth uses both changes at 1,024, trading
  about 3% of guard-only throughput for much smaller streaming gaps.
  Cold setup goes from 58.6 to 65.8 s. Use the original for cold-heavy
  traffic. See returning.patch for the final scope.
* **offset** runs 12 24 2 with 0.18 s between warm submissions.
  wh4096 is the control, whg uses the combined build. Cold setup
  increases from 76.7 to 85.3 s. Same cache as screen.
* **pressure** runs 24 8 2 with max-model-len 16,384 and eight slots.
  wpCHUNK-MiB uses the original core. At 4,096, increasing the CPU cache
  from 256 to 2,048 MiB alone raised TPS from 91 to 131 and eliminated
  22 full misses. wpg also applies both scheduler changes at 1,024.
* **mixed** runs 32 0 2, stagger 0.20 s. The two resident models share
  a 32-request cap with vision towers on disk. The primary changes
  from 4,096 / 6 GiB (wmctl) to 1,024 / 12 GiB (wmcand).
  Cold setup for 1,794,048 tokens rises from 620 to 710 seconds. Warm
  prefill falls from 216,736 to 110,240 tokens despite no complete
  misses in either arm. The two return waves save 30.4 seconds.
  At that average saving it takes about six similar waves to repay
  the cold cost. With only two returns the original wins end to end.
  One run cannot predict the exact crossover on other traffic.

## Rejected changes and limits

A 24 GiB primary host cache failed fleet admission with the required
8 GiB floor. A 20 GiB candidate loaded but the container was OOM-killed
on the second vision tower. At 12 GiB the image and text switches passed.
Retain the 1 GiB secondary cache and independent model state. Disk here
describes the vision weights. Returning contexts use VRAM and host RAM.

The upstream reply snapshot requires nearest resume and a single GPU.
Active KV streaming requires a compatible sparse architecture. Neither
meets this exact TP2 contract. Muse uses the ordinary cache dtype selector,
not the rotated low-bit opt-in. The full and sliding attention and draft
paths would need new kernels and lossy quality qualification. No new
precision or KV persistence layer was shipped. Copy and restore overlap
remain managed by the existing runtime. The short profile specifically
reduces redundant computation and protects in-progress decodes.
