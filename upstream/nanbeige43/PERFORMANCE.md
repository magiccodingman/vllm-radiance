# Nanbeige IQ8R throughput on one R9700

For concurrent text workloads use the opt-in **throughput** variant. Keep the original draft profile for solo work. Both use the same [verified RAD2 file and plugins](README.md), INT8 KV and DFlash2 at seven proposals solo and three from two active decodes. The throughput YAML raises the token budget from 2,048 to 8,192 and admission from 32 to 64. No new weights, LoRA changes, kernel overlay or production settings are needed for this profile.

```bash
python3 "$KIT/profiles.py" iq8r throughput "$BUNDLE" "$WORK" > "$WORK/config.yaml"
```

Use the [standalone launch example](../../docs/getting-started.md#standalone-example-with-nanbeige-iq8r) with this YAML. Roll back with the draft variant and the same mounts. The main resolver remains a reference to the earlier measurements.

## What actually improved

Matched 512-token cold prompts, greedy completions on one gfx1201 GPU. Run 4gujhVXm arms 0 and 1. Numbers are medians of wave medians for latency and stream speed, medians of whole-wave output TPS for throughput. Clients are submitted together. Wall TPS includes prefill. Stream speed starts after the first burst.

| Clients | Output each | Waves | Draft to throughput TPS | Median first token s | Stream TPS |
|---:|---:|---:|---:|---:|---:|
|1|128|3|195.8 → 193.1|0.051 → 0.054|210.9 → 208.6|
|8|128|2|634.2 → 644.1|0.393 → 0.447|114.0 → 114.3|
|32|128|3|795.9 → 889.4|2.324 → 1.384|57.2 → 50.7|
|32|384|1|1285.3 → 1310.3|2.343 → 1.458|61.9 → 57.0|
|64|384|1|outside prior cap → 1380.5|5.102|37.5|

At C32 short, output rose 11.7% and median TTFT fell 40.5%. Individual stream speed fell 11.4%. The change helps get more prompts through prefill together. A separate fixed-64-slot budget sweep at C32 (d9BCTZD8, 192 output) measured 1035, 1081 and 1103 TPS for 2048, 4096 and 8192 tokens. A single wave per setting supports the direction, with both settings changing in the profile comparison.

Solo prefill barely changed. The budget sweep at 32,768 input with 128 out took 10.00 s to first token at 2048 and 9.99 s at 8192. At 8,192 input, four clients improved from 60.6 to 66.0 wall TPS in the profile comparison but TTFT grew from 4.98 to 5.52 s. One 65,408 + 128 completion took 33.41 s to first token and decoded at 79.3 TPS (3.66 wall TPS). The 24.93 GiB INT8 cache planned 262,624 tokens. Never multiply the 64 slots by the 65,536 context ceiling as a capacity claim.

In a second C64 512+384 comparison (NLywXynD arms 3 and 4), the 8192 budget returned 1500 and 1468 TPS versus 1460 and 1428 at 4096. Earlier single waves in separate sessions favored 4096 (1433 vs 1381). Treat the difference as uncertain. Use C32 for shorter waits and C64 when overall throughput matters more.

## Alternatives

Run l0Ex511j, 512 in and 128 out, fixed 8192 budget. Each C32 and C64 point uses two waves.

| Policy | C32 TPS | C64 TPS |
|---|---:|---:|
|7 → 3, INT8 KV|933.6|918.5|
|Also draft-min-accept 1.6|741.2|804.6|
|Instead cap draft lanes at 32|920.3|883.0|
|Target only|826.0|864.5|
|7 → 3, E4M3 KV|898.7|895.7|

Additional gating lost throughput here. The acceptance cutoff also dropped C8 from 653.6 to 392.8. Keep the existing depth adaptation without these extra gates.

FP8 KV worked with the experimental GQA6 readers and existing native writer. Device profiling confirmed E4M3 for KV store and causal and noncausal attention. The cache uses native conversion to wider arithmetic, with no claim of FP8 matrix multiplication. The planner offered 266,720 tokens (+1.6%). Solo wall TPS fell from 194.6 to 148.4. A single 32K run improved stream speed from 102.5 to 119.4, with wall TPS moving from 11.43 to 11.95. Across 211 identical adapter-free BF16 histories, both IQ8R variants matched top-1 at 210 positions. Mean full-vocabulary KL(BF16 || IQ8R) went from 0.002390 to 0.008286 nats and maximum KL from 0.0361 to 0.8281. The BF16 reference used INT8 KV throughout. Keep E4M3 experimental.

## IQ8R dispatch and numerical limits

In the initial 34-step target profile (d9BCTZD8 arm 4), four IQ8R GEMMs accounted for 71.34% of summed device site time. The gate/up projection alone accounted for 31.16%. These shares identify a probe target and cannot predict an end-to-end speedup.

The [dispatch logs](evidence/tuning-dispatch.txt) distinguish loading from selection. The first two attempts loaded a plugin but libr4d won by plugin order (4gujhVXm arms 4/5 and xdWjjs4t arms 0/1). Treat their timings as stock only. Explicit ordering selected nbkw2 across 44 operation bands in NLywXynD arm 0. Comparing two waves per tile with stock four at K3072 N21504 on the narrow path, the 512+256 C1 medians were 196.1 and 183.7 TPS. All three paired output digests differed, including differing draft acceptance. C8 512+128 yielded 650.6 vs 646.3 TPS with all 16 digests matching. The solo 8K digest differed. Compiler and scheduling variation remain possible. No speedup on equivalent work is established.

Target-only forced replay (NLywXynD arm 1 vs 4gujhVXm arm 2) agreed on all 211 top tokens but showed nonzero logit distribution changes. The stock IQ8R distribution reproduced the earlier 2048-budget, 32-slot base control on these histories. The FP8 KV replay used a 2048 budget with 64 slots, the new INT8 replay used 8192 with 64 slots. These were short solo histories. [Per-position KL](evidence/tuning-kl.json) preserves all five comparisons. Full sequence parity across batch shapes remains open. Neither experimental plugin is selected by the throughput profile.

## Reproduce and review

* [Timing summary](evidence/tuning.csv) and [individual waves](evidence/tuning.jsonl) include each arm, the tested lengths, gate counters where available and per-client hashes. [Experiment instructions](experiments/README.md) cover the separate plugin builds. All runs used standalone revision 127f164786e107d2c93c7021d9711db1c06a4a43 and the [same bundle](evidence/iq8r.json).
* Use the [probe setup](README.md) with a JSON array in each tasks file. Each tuple lists prompt length, submitted clients, output tokens and repeats. For example, `echo '[[512,1,128,3],[512,8,128,2],[512,32,128,3],[512,32,384,1],[8192,1,128,1],[8192,4,128,1]]' > a0/tasks`. Repeat in a separate directory for each profile. The probe sends one excluded 24-token warmup, generates unique synthetic manifests with coding, planning, SQL and scheduling tasks, suppresses EOS, checks output length and rejects cache hits. Keep the same order and trial numbers. Use an isolated endpoint with no other clients.
* Recompute the summary with `python3 experiments/table.py` from this kit. For private runs, experiments/export.py accepts directories with exit-status.txt, a JSON plan of [format, KV, width, budget, serialized tasks, options] rows and arm directories a0, a1, etc. The options kernel and seqcap identify the plugin trial and admission limit. The normal limit in this study was 64. Render YAML explicitly and verify selection from the server logs.
