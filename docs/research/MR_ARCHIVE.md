# Research merge request archive

Reviewed against main at `48ff390568a33687b62fb69b099e1a898be2ba50`. These are historical experiments. Use current release guidance for deployment.

## Decisions

- !11, !37 and !43 retain the mixed-quantization lab, Flash-Next donor and device-bank graph work. They depend on earlier runtime versions or have unresolved gates. Keep the original evidence for reproduction.
- !60 used an older capacity driver interface. Use `benchmarks/bin/run_serving_capacity.py` for the current wave clock and cache metrics.
- !61 supplied the host KV receipt checks for empty token lists, missing text and missing termination. The CPU regressions also use !63 fixtures. Keep the current timing and cache checks. Tracing and scheduler overlays stay experimental.
- !62 measured [QSA packing](../../benchmarks/results/20261205-qwen4-phase2/qsa-packaged-matched.json) on the earlier FP8 profile. Median time to first token fell from 6.65 to 4.63 seconds at 32,512 input tokens and concurrency one. Revalidate on the current Quark profile before considering activation.
- !63 predates the !112 serving profile. The [BF16 reader check](../../benchmarks/bin/check_qwen4_bf16_engram_checkpoint.py) and [packaged results](../../benchmarks/results/20261205-qwen4-amd-mxfp4/full-bf16-engram-reader.json) cover 461 direct reads per backend before GPU staging. Run the command below separately for each backend in a compatible image with the indexed AMD checkpoint.
- !64–!75, !77–!102 and !106 form a stacked history through !106. !109 imported selected diagnostics and evidence. Preserve that selection and keep the old runtime experiments off by default. !76 remains separate as the IE-014 rejected-candidate record.
- !103–!105 and !107–!108 are covered by the [Matrix Hail Mary manifest](../numerical-assurance/mhm-preservation.json). Run `python3 tools/verify_mhm_preservation.py` to verify the preserved files.
- !111 and the later source branch tip `7df0c1c932b43e7a853fbee6d86491c599d3209d` are both ancestors of main.

## Reproduction

```bash
python3 -m unittest discover -s tests -p test_qwen4_hostkv_repeatability.py
for reader in pread io_uring; do
  python3 benchmarks/bin/check_qwen4_bf16_engram_checkpoint.py --model "$AMD_CHECKPOINT" --backend "$reader" || exit 1
done
```

## Reviewed heads

Use the listed commit in the original GitLab repository. If needed, fetch the source branch or the merge request head while available. Check the revision before replaying.

| MR | Research | Reviewed commit |
|---|---|---|
| !11 | Qwen3.8 mixed INT4/FP8 quantization laboratory | `2c92ecf0cfd1cd2873616b47dd4ea50c080975d0` |
| !37 | Native Flash-Next tiered MoE / mmap PLE for RDNA4 | `b5208d32b8c024181a182b7e8fbdf5dff368bcf2` |
| !43 | Flash-Next v2 device-managed expert bank for RDNA4 | `fae2442c9d9b60d1ba9f96d063eb0e984dafad4c` |
| !60 | Qualify Qwen4 serving capacity on dual R9700 | `d72e84a467fd8d7f788aa038cc55a60d9a587b88` |
| !61 | Isolate Qwen4 concurrent KV restore divergence | `708ad860d3f18e007ba6bfa4f5da100de928108d` |
| !62 | Qualify an opt-in RDNA4 QSA launch policy | `c55ded65cc3357f4ffd2db07fd9385d041973b37` |
| !63 | Qualify stock AMD Qwen4 Quark MXFP4 on RDNA4 | `56105666e70270f85fa6386c382aeff3356f918d` |
| !64 | IE-002 diagnostic foundation and research organization | `fab27b0e9b9fd3246df4d41a42cd2c00b10d4a38` |
| !65 | IE-003 maintained numerical diagnostics | `6571c742f015965aed28f544326e016bc57314d8` |
| !66 | IE-004 native forced-history diagnostics | `faa0742bb80670e991c0bd958dd90f6a81dcacf5` |
| !67 | IE-005 natural failure to diagnostic witness | `96e65668cf6ed5c8db4b2fbdaabfe19febb39e39` |
| !68 | IE-006 numerical audit and native state review | `4d188a387323eea0b9853958f0fb614ebc516a47` |
| !69 | IE-007 state producer and portable numerics | `3d02c87a12d7e202da753e491f96c24964b68c72` |
| !70 | IE-008 causal prefill localization and numerical replay | `1e89ff8be2741f2848372f760b3c568f1d12c07b` |
| !71 | IE-009 target-preserving dispatch and combined review | `d45739e468cd1ee4eab1921082b24665b6a155bd` |
| !72 | IE-010 controlled repair and cross-model review | `f73410cc7ef88f8960d2edbf72d4a7efb7ed6697` |
| !73 | IE-011 Timestamp witness and strict parity review | `76a8ad7631a514c9a35131215c8324fbdc940ff1` |
| !74 | IE-012 target execution contract and fallback review | `42a2dcc35d978c8d1a486d76bea840f9b4363e70` |
| !75 | IE-013 independent canonical numerical reference | `1247178e9b99a5a9a20e693a63f3888041b21d86` |
| !76 | IE-014 bounded Qwen4 release review | `ae5077ceb3c2575e1b512e04ddcd3121a1182f42` |
| !77 | IE-016 QSA selector replay | `2aede7913e085f9b3d66d2940de2b760849f1901` |
| !78 | RAD-DOT-PROJ-001 indexer projection candidate | `5d3b68c387407f573931c348a94bf17011a9dca5` |
| !79 | RAD-DOT-PROJ-002 stock-K query candidate | `aebc92f74fa24d8cad8843e0fe69ef8046e9c7ce` |
| !80 | RAD-DOT-TSTAMP-003 Timestamp factorial | `c1dafe15342435a72e0a58d91b1cc3c5af12baab` |
| !81 | RAD-DOT-TSTAMP-004 layer 3 trace | `281891fa4539ed6ced3ef56917fb438b09568aaa` |
| !82 | RAD-DOT-HC-005 passive layer 3 projection trace | `0300b1490631569cc8d2d2817957afdc3aa7d978` |
| !83 | RAD-DOT-GEMM-006 checkpoint-backed HC replay | `c765d50666c736003860b86f606c230838c0edbb` |
| !84 | RAD-DOT-DOWN-007 fixed-accumulation diagnostic | `f8a6d1f4343ea1269157eeffee23918ae8ba8ba7` |
| !85 | RAD-DOT-ORACLE-008 one-row causal intervention | `0405991de396b7471ab48ac6558ac36dc8fb641e` |
| !86 | RAD-DOT-HC4-009 layer-4 attention trace | `8d02a1a8b0b6398dcda9696319f71ea8a2b0c132` |
| !87 | RAD-DOT-HCFAMILY-010 checkpoint-backed comparison | `7c3fa5d6d541874e113571ad5989a97d3dc634ed` |
| !88 | RAD-DOT-HCCAND-011 bounded FP64 diagnostic | `d515538eaa0527b267214556ebb32a986480740b` |
| !89 | RAD-DOT-HCFP32-012 fixed-tile screen | `1adf2dc9b44d033c6c439f607b4e1c675e5f63e7` |
| !90 | RAD-DOT-HCORDER-013 stock ROCm dispatch | `cdfc0f41c064d323a21fc04748c1646885bdc11a` |
| !91 | RAD-DOT-HCTRACE-014 exact stock objects and reduction replay | `ab0a50c239b3f1f3f93533d9b07f3644b56d69e2` |
| !92 | RAD-DOT-HCSKINNY-015 full-row CPU prerequisite | `9568c2df87d9597caf0e7ce76fc9b7a6b579e8c9` |
| !93 | RAD-DOT-HCRAW-016 exact missing row custody | `4af1cb2855d7f4017347e2edaedbd54a422aaa1e` |
| !94 | IE-017 batched gfx1201 stock-order projection | `377444b9ffa23c93561e2ff730d33c8518d4cf81` |
| !95 | IE-018 focal GDN layer-5 localization | `4effa5b5e0bff152070153cd0c8855e3b6e69707` |
| !96 | IE-019 GDN batched stock-order screen | `181f5b6c776bc340065d44f514e6f334d0a3d8ca` |
| !97 | IE-020 stock WMMA accumulation order | `dff4377bf43eca23a72fcbff69fd19da619a5b7c` |
| !98 | IE-021 GDN projection family qualification | `5edd7a0667969107c30f02fb5ddbf4c7423535b0` |
| !99 | IE-022 shared gate-up and routed MoE parity | `185d94e078679ba960dee1f0acec8db0b8285dad` |
| !100 | IE-023 expanded exact parity qualification | `74a1be3089258fa1e9be84dfd7a6a7e03ceba7a8` |
| !101 | IE-024 graph integration and mixed parity diagnostics | `38f66c3eebc593b1ffab070f4abd0bb3f757b570` |
| !102 | IE-025 Universal Radiance Numerical Assurance | `6fae4632448e2865c164b8ccc9f62257cc7af49f` |
| !103 | MHM-001 fixed-order BF16 GEMM research | `ad767dc23b226937ab7068b62a78cbbfeba54956` |
| !104 | MHM-002 performant invariant BF16 prefill research | `50ac64f6bfa3a44cf76b5c15ef418199b7ebf3cd` |
| !105 | MHM-003 experimental invariant BF16 backend | `8f080388e1cf65b3f629849aa41a97d6a24475b7` |
| !106 | IE-026 Radiance Numerical Backend Qualification | `01f9a5af3852516a1112d3fda46dd74002d95a00` |
| !107 | MHM-004 certified fast exact BF16 arithmetic | `5e35f96033e03244c75c5f9dd46b52a48cd31a30` |
| !108 | MHM-005 open numerical research | `bd12372c60945a5b024e1fe5c3e6370f41e19552` |
| !111 | IE-026 A12 · Layer-29 GDN numerical assurance continuation | `c58fa7943dff9f5e7a202d98c953dcc23776c1c2` |
