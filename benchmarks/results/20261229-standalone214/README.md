# Standalone 2.14 screen on AI Deploy

[Commands](../../../upstream/standalone-214/README.md) and [interpretation](../../../upstream/standalone-214/GPU.md).

- throughput.json gives measured configuration, executable and architecture plugin digests, GPU-wide memory samples in GiB, dispatch selections, observed policy rows and aggregate results. The hashes identify the inputs before the private bind-address edit. A spec lists concurrency, prompt length, forced output length and trial. The draft vector counts proposed and accepted tokens. Waves instead supply separate named fields. TTFT for waves is in seconds, for spec rows in milliseconds.
- checks.json records signed adapter, vision, vector, tool, visible-answer and fixed-history checks. Outputs, score lists and ordered sets of output hashes are represented by SHA-256 where bulky. No credentials, server dumps or user conversations. In the fixed comparisons aa means 2.13 and ab means 2.14. The full_tp arrays count identical full greedy generations and total pairs.
- betterbench.json contains the CLI revision, profile, exact raw-results hash and measured rate samples. Server counts include warmups. Per-category samples are decode rates, with no inter-token latency claims. Aggregate rates include prefill.

| Keys | Experiment |
|---|---|
| a1, a2 / b1, b2 | 2.13 / 2.14 TP1 and TP2 auto mixed matrix |
| w0, or2 / w2, wr | Original and repeat for TP2 auto on 2.13 / 2.14 |
| w1, ws | 2.14 TP1 auto and TP2 shared fixed short waves |
| ar, hy, nod, limit2, limitw | TP2 native adaptive, hybrid, target only, max lanes 23 on mixed and short |
| dualpin, q64 | Independent 2.14 TP1 replicas and TP2 with 64 slots and a 16K cap |
| ctx1, ctx2, oldctx | 2.14 TP1, TP2 and 2.13 TP2 long-context series |
| gateoff, gateoffw, gateonw | TP2 forced and short gate ablation followed by an unmodified short recheck |
| ml, nb | TP2 Muse signed Q/V and TP1 Nanbeige IQ8R step-51 adapter |
| vc2, tools2 | Synthetic vector toggle and chat/tool loop |
| gpuvis, vram, vdisk, vsmall | TP1 VRAM, **host RAM**, disk and auto with a 256-token cap |
| fp, fpauto, f2 | Vision fleet TP1 RAM, TP1 auto and TP2 RAM |
| fsx, f1r, ftx, f2old | Text fleet TP1 auto, TP1 RAM, TP2 RAM and 2.13 TP2 RAM |
| ans1, ans2, ans0 | Low effort final answers on TP1, TP2 and 2.13 TP2 |
| bb1, bb2, oldbb | BetterBench standard TP1, TP2 and 2.13 TP2 |
