# Muse Glimmer 1.5 official 30B weights on Radeon AI PRO R9700

Experimental catalog entry, 21 December 2026. See the [adapter](../../upstream/muse-meta/README.md),
[publisher pins](../../upstream/muse-meta/pins.json), [observations](../../benchmarks/results/20261221-muse-meta/receipts.json)
and [standalone IQ8R policy](MUSE_SCHEDULING.md). Main base 2325d62d5e59ae72ba21f5246a0849a9983af0cd.
The W4A16 implementation is in bc76b624 and the optional conversion in 61251138.
Receipts give image IDs, launch arguments, selected environment, resource samples,
token IDs, streaming observations and dispatch evidence. No automatic selector change.

## Short matched control

Aggregate wall output tokens/s, including input processing. Greedy, cached prefixes
disabled, 171 input IDs and 128 forced output tokens per request, then a separate
2,048 input / 64 output panel. A single completion call submits the prompt list.
Change token 150 in peers. These are correlated coding prompts. Use this panel
to isolate changes within an engine. Different draft weights, schedulers, KV
allocations and runtime implementations confound cross-engine attribution.

| Session / lane | TP2 path | Solo | C4 | C8 | C16 | 2K C4 |
|---|---|---:|---:|---:|---:|---:|
| qmCkDQTC a0 | standalone IQ8R target |36.9|141.1|268.2|475.7|58.8|
| qmCkDQTC a1 | IQ8R width 3 |113.0|356.4|600.5|831.8|79.2|
| fd19zdg6 a0 | INT4 eager |16.4|41.7|95.0|168.5|23.6|
| Li2YTBQi a0 | INT4 graph |21.1|64.4|141.6|204.3|26.4|
| zYJmweNa a0 | INT4 graph width 3 |48.1|105.9|297.2|353.3|31.4|
| Li2YTBQi a1 | INT4 graph width 7 |65.9|126.2|298.4|296.6|38.4|
| QBwN3mea a0 | NVFP4 eager |12.3|33.5|78.5|109.5|15.8|
| zYJmweNa a1 | NVFP4 graph width 3 |33.4|90.2|218.3|265.3|22.8|
| zYJmweNa a2 | NV to MX graph width 3 |48.1|105.7|295.1|356.1|47.5|
| Mxltze4t a0 | NV to MX graph width 7 |66.0|155.1|363.0|354.8|78.1|

- INT4 decode graphs lifted solo throughput 29%. Width three more than doubled
  that graph result. Width seven traded C16 throughput for better solo latency.
- GGZ14-derived W4A8 improved on our experimental NVFP4 W4A16 width-three
  implementation by 44% solo and 34% at C16. Both ranks reported 260 fused
  linears on FP8 WMMA. Model loading dropped from 14.71 to 12.16 GiB per rank.
  Relative weight L2 changed by 11.16%. Preserve originals and keep this opt-in.
  No speedup over a publisher-native runtime is claimed.
- Li2YTBQi finished both INT4 lanes. The subsequent MX startup failed when an
  experimental profile.py shadowed Python's standard module. Renaming it to
  recipe.py allowed the isolated Mxltze4t retry to finish. Session status and
  lane status are separate. Some early runs only retain the startup tail.
- Meta W4A16 uses original block codes with BF16 activation and BF16 KV here.
  The official assistant is separately materialized to BF16. The IQ8R control
  uses standalone exact TP, INT8 KV and the bundled drafter. The [Meta ROCm
  export](https://github.com/meta-models/muse-inference/blob/3b5f4d2c176cfd2a0e26d38f4eef993bda743196/docs/rocm.md)
  is a separate comparison requiring different assets.

## Separate streaming clients

One synchronized wave per cell. TPS includes prefill. All five dual-card
routes reached 32 running sequences for 171+128. A sampled running gauge
can retain a previous wave at a boundary. Do not interpret individual samples
as concurrency above submissions or these tests as sustained limits.
8K and 32K include 128 generated tokens. Long inputs cycle a short fixture.
Their timings measure prefill cost, not retrieval accuracy. C32 first is
p95 seconds to the first streamed chunk. A chunk can contain multiple tokens.

| Session / lane | TP2 route | C1 | C2 | C8 | C16 | C32 | C32 first | 8K C4 | 32K solo |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DGf4DwNc a0 | IQ8R fixed 3 |113.1|217.2|590.5|781.7|990.6|1.83|45.1|13.1|
| DGf4DwNc a1 | IQ8R 15 shortened from 3 |195.2|353.1|586.9|778.3|1007.9|1.83|52.6|13.3|
| b6HIWEH4 a0 | INT4 width 15 |91.4|166.3|276.0|282.0|389.6|4.52|18.3|4.3|
| b6HIWEH4 a1 | NV to MX width 15 |51.8|117.7|306.8|294.8|594.3|2.16|39.1|7.9|
| b6HIWEH4 a2 | NVFP4 width 7 |48.6|96.3|234.1|230.8|270.8|6.15|13.4|3.2|

Keep standalone IQ8R switching. The solo gain is 73% relative to fixed three.
The C32 spread is small. A separate prompt-list check kf1Ei1VR a0 gave 1,057
at C32 with fixed three. Meta streaming used 6 GiB FP8 KV per rank and
a 4,096-token scheduler budget. Observed peaks were 22.46, 22.96 and 24.72
GiB per rank respectively. IQ8R dynamically reserves cache, so differences
in total usage cannot be counted as additional KV capacity.

TP1 Ta59Jzmz on device zero used 2 GiB FP8 KV, 1,024 scheduled tokens and
eight slots. INT4 width seven reached 47.9/82.8/128.2/186.3 at C1/2/4/8
with 26.48 GiB peak. NVFP4 target alone reached 6.7/12.6/24.3/45.1 at
26.42 GiB. No TP1 NVFP4 assistant fit claim. The C1 8K runs reached
10.3 and 3.7 TPS. Use INT4 to explore the single-card official models.

Run review.py with the original INT4 tokenizer.json to audit the rows.
INT4 scored 6/8 and the others 7/8 on the small answer panel. All missed
string reversal and INT4 also missed decimal ordering. These samples cannot
establish model quality, draft parity or production suitability. Investigate
small-M packed multiplies and prefill first. Compare any lossy conversion
with a larger held-out reference before considering promotion.
