# INT4 Efficient scheduling and vocabulary experiments

See also [DFlash2 precision, head sharing and verification](MUSE_DFLASH2.md).

[Baseline and artifact identity](MUSE_EFFICIENT.md) • [Retained measurements](../../benchmarks/results/20261222-muse-tuning/receipts.json)

AI Deploy, 22 December 2026. Two gfx1201 cards, standalone Radiance with
!118's INT4 Efficient DFlash2 file, TP2 exact, INT8 KV, 32 slots, 131072
context, four CPU cores, 36 GiB host ceiling. The prior 262144 context
reservation is larger. Here device memory peaked near 24.5 GiB per rank.
No change to model weights, sampler, production profiles or releases.

## Scheduler and cache

Session cU4HXt4l. Independent synchronized greedy requests. 171-token
coding prompt plus one altered ID in peers. Output wall tokens/s includes
prefill. C32-long doubles generated length to 256. Remaining columns use
128 outputs. The last two waves use 8064 input IDs and 128 outputs.

| Lane | Tokens per batch | Cache | C1 | C8 | C16 | C32 | C32-long | 8K fresh | 8K repeat |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| a0 |2048|off|223.3|611.3|717.6|711.0|845.3|49.0|49.0|
| a1 |4096|off|221.9|610.0|749.0|767.1|882.3|48.6|48.5|
| a2 |4096|on|219.6|601.9|740.7|746.9|876.5|48.6|116.6|
| a3 |2048|on|219.3|602.0|697.6|703.0|838.1|48.5|116.3|
| a4 |2048|off|171.8|600.1|710.0|699.1|838.0|48.4|48.5|

a0-a3 propose 15 draft tokens and shorten from three decoding sequences.
a4 uses seven and shortens from five. At C4 a4 reached 467.9 vs a0's
404.0 but surrendered 23% solo. Keep 15/3 for general use. 4096 raised
C32 wall speed 6-8% for the two cache settings, and 4-5% for the longer
generation. Prompt scheduling and startup costs explain part of the high
concurrency gap. The exact contribution of body kernels remains open.

With 2048 MiB prefix cache and 16 checkpoint slots the second 8K prompt
reused 6144 tokens. TTFT fell from about 2.03 s to 0.50 s. Slots preserve
sliding-window state including the drafter. This is a best-case exact
repeat. Do not project the same hit rate onto live agent histories.

## Packed output projection

Use the !118 reference commit 0b5fc2e0673a775523843fa21004cc3f091eeea3.
In a new temporary directory place that commit's museqad.hip and projection.inc.
Keep the matching Radiance ABI headers and existing architecture plugin.
Run the following from upstream/muse-meta with absolute WORK and ABI.
Compile inside the original build image
`sha256:439edaa8f0c4be4a3728e528f87b8a2ea1f051f34cf10b27caa4bd94f562eda7`.

```bash
python3 build_head.py "$WORK"
args=(-std=c++17 -O3 --offload-arch=gfx1201 -I"$ABI" -I"$PWD" -I"$WORK")
/opt/rocm/bin/hipcc "${args[@]}" check_head.hip -o "$WORK/qad-test"
/opt/rocm/bin/hipcc "${args[@]}" -fPIC -shared "$WORK/grouped.hip" -o "$WORK/grouped.so"
# In a guarded GPU lease only
LD_LIBRARY_PATH=/opt/rocm/lib "$WORK/qad-test"
```

The initial test container M0BDth0a lacked the library path. It restored
without GPU test results. wR2JOXmQ performed the comparison on card zero.
For the candidate lane only, substitute grouped.so at the original
kernels/museqad.so mount. No file, training scale, vocabulary partition,
embedding lookup, NVFP4 or M<=4 dispatch changes. The new path uses
16/32/64 row tiles as M grows, and two lanes read adjacent 16-byte code
vectors. Lane shuffles recover the original order for four successive
WMMA updates. This reuses the same scale and offset. Keep the reference
plugin for immediate rollback.

The isolated test checks all FP32 words with synthetic packed INT4 data
and the full TP2 rank shape N=101024 K=6656. Each head_ms row stores M
followed by elapsed milliseconds for reference, tile 16, tile 32, tile 64,
reference. Timings are
the median of seven four-launch averages per shape and path. Only the new tile
appropriate for M is selected for serving. No full-vocabulary accuracy
claim on real hidden states follows from this synthetic test.

### Integration panel

Run traffic.py in chat mode with the receipt config, then panel_ids.py with
the same output directory while the server is still warm. Retain ordered
token ID hashes. The 55 sequences here include 1, 4, 16, 32 short
requests followed by two identical 8K inputs. All 55 matched both
reference runs, including exact equality between the two 8K generations.
This checks candidate versus stock speculative execution only. Existing
!118 target-versus-draft failures remain open.

| wR2JOXmQ | C1 | C4 | C8 | C16 | C32 | C32-long | C1 repeat |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock before |166|313|571|736|660|873|165|
| Grouped |237|427|628|761|766|907|237|
| Stock after |165|312|564|729|739|876|165|

Both stock lanes were slower solo than cU4HXt4l a2 with the same
configuration (220). The cause is unresolved. Use the smaller gain
against the faster prior result for planning, around 8%, rather than
projecting a universal 43% speedup. The grouped path still exceeded
both controls for 256-token generation at C32 by about 4%.
Long 32640-token prefill remains a separate limit. The candidate
took 8.81 s to first token fresh and 0.57 s repeating with 30720
cached input tokens. The head cannot eliminate the cost of fresh prefill.

### Crossover check on two independent servers

gFZ0oI5F used the !118 chat template and 4096 scheduled tokens, one
server per card, no prefix caching, two CPU cores per server and a
shared 32-client workload. Warm both servers before the timed waves.
The two adjacent candidates were bracketed by the original implementation.

| Lane | Plugin | C1 | C2 | C8 | C16 | C32 | C32-long | C32 repeat |
|---|---|---:|---:|---:|---:|---:|---:|---:|
|a0|Stock|147|287|514|698|926|1068|914|
|a1|Grouped|158|310|520|738|952|1107|945|
|a2|Grouped|157|310|519|737|950|1105|947|
|a3|Stock|146|287|484|688|913|1057|910|

For this model, use one TP2 process for low concurrency and try the
replica pair for a busy queue. Keep DFlash2 15/3 and the 4096 budget.
The 1107 result uses 256 tokens out. IQ8R's previous 1008 TPS with
128 tokens out remains ahead of the 945-952 measured here on that
length. Test matched independent coding sessions before revising routing.
The single-card replicas exercise the full N shape but only TP2 has
the exact 55-sequence panel. Investigate the slower TP2 stock lane and
test separate long histories before considering any default change.

The candidate binary SHA-256 was
`61bce4896cf31ec2535ad9f4893990c6708f0530bc9d013f9762e5e2786ba3c9`.
Check receipt plugin sets by digest. The original kernel digest is
`b7647fe0fd4a20e28bcb8059234cd6c98a197f811f824bc3e8df12af490cbe3c`.
Run review.py as in the baseline and keep the tuned paths experimental.
