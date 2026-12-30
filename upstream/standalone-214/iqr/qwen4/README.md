# Qwen4 35B A3B routed expert source screen

**For the first memory-constrained conversion, use the original BF16 checkpoint.**
Keep the 32 published outlier experts, use four-bit trellis gate/up at gain 1.12,
and fit each down projection to its own activation statistics where available.
Keep a pooled fallback. Keep vision and the FP8 n-gram table disk-backed.
The measured experts give little reason to convert either NVIDIA checkpoint again.

For the smallest expert reads use the IQ4R-S W4NL down projection. For better
reconstruction try four-bit trellis down with the same small trunk. With 10,208
ordinary experts the extra 57,300 plane bytes per expert cost 557.82 MiB.
This hybrid is a proposed build. Check gfx1032 kernel support, actual transfer
amplification and token latency before accepting the extra traffic. A published
[IQ4R-S](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iqr-v4/tree/55a158458c)
is a ready control. Its reported 0.02451 KL is a top-512 benchmark on different
calibration, not a prediction for a rebuilt model.

## What actually ran

The experiment used one Radeon AI PRO R9700 and standalone Radiance 2.14.0
at 9de96b5faed138c869a36611e8f269d229454c4c with the [conversion patch](../convert.patch).
The calibration-aware GPU path reported gfx1201 and Hessian use. The driver
uses the converter's quantization loop and the core's decoder. GPU registration
does not prove device dispatch for every substep, particularly W4NL.
The 288 measured encodes cover 12 routed experts in six layers, three sources,
four gate/up encodings and two down encodings with two calibration choices.
The eight pairings per expert and source reuse the same decoded projections.

The primary table averages ten normally quantized experts equally. The two
additional stress cases (36/17 and 39/200) are in the published BF16 protection
list and remain in [panel.json](panel.json). Layer 11 expert 154 is protected
by an older ten-expert overlay but outside the newer list. Samples were selected
before scoring and are neither random nor weighted by routing probability.

| Source | Down | Gate % | Pooled % | Individual % | Extra % | Total % |
|---|---|---:|---:|---:|---:|---:|
| BF16 | W4NL | 3.752 | 8.793 | 6.624 | 9.884 | 9.884 |
| NVFP4 | W4NL | 3.756 | 8.775 | 6.621 | 9.881 | 16.999 |
| FP4-Local | W4NL | 3.757 | 8.784 | 6.616 | 9.853 | 18.918 |
| BF16 | U4 trellis | 3.752 | 6.969 | 5.244 | 8.333 | 8.333 |
| NVFP4 | U4 trellis | 3.756 | 6.969 | 5.238 | 8.329 | 16.163 |
| FP4-Local | U4 trellis | 3.757 | 6.950 | 5.238 | 8.308 | 18.171 |

- **Gate, pooled and individual** are relative RMS projection errors against
  each decoded source. For reconstruction residual E, weights W and Gram H,
  compute sqrt(trace(E H Eᵀ) / trace(W H Wᵀ)). Gate uses the layer Gram.
  Both down fits are evaluated on the same expert Gram. Individual fitting won
  10/10 per source for both formats. This is an in-sample advantage. Radiance
  already selects per-expert Grams when present with sufficient rows.
- **Extra and total** compare the entire isolated expert output after individual
  fitting against its own decoded source and against the BF16 source, respectively.
  Each uses the same 384 deterministic Gaussian rows shaped by the layer's
  gate/up second moment, SwiGLU, then down projection. The rows are synthetic.
  For BF16 with W4NL, individual fitting also improved this output metric on
  7/10 ordinary experts. Average error fell from 11.156% to 9.884%.
- BF16 gate/up gains 1.06, 1.12 and 1.18 gave 3.764%, 3.752% and 3.776%.
  A three-bit gate/up control at gain 1.08 gave 7.333%. The screen found
  no compelling gain change. The small source-relative differences should
  not be read as a meaningful ranking of intelligence.

## Scope and provenance

The common BF16 Grams come from [gostar77, grams-long](https://huggingface.co/datasets/gostar77/qwen4-35b-a3b-hessians/tree/437eb2d2d02eb9c031f96bc0ac5743eddf4154c3/grams-long),
4,450,416 tokens. The paired rank gate/up files are duplicates. The down files
cover different routed rows and are summed. Individual files have 11,030 or
more rows. Synthetic rows approximate the layer input without conditioning on
router decisions. No teacher generation, end-to-end KL, PPL, target behavior,
RDNA2 dispatch, memory admission, DFlash2 acceptance or token timing was tested.

[Qwen BF16](https://huggingface.co/Qwen/Qwen4-35B-A3B) provides the common
coordinates. [NVFP4](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4)
uses W4A4 experts. [FP4-Local](https://huggingface.co/nvidia/Qwen4-35B-A3B-FP4-Local)
uses distilled W4A16 experts, MXFP8 on other components and NVFP4 PLE.
Both indexes include MTP. The screen decodes E2M1, E4M3 block scales and
FP32 secondary scale into FP32. It omits activation quantization. The BF16
comparison includes changes from distillation and cannot capture compensation
elsewhere in FP4-Local. An FP8 PLE export would also need separate work for
FP4-Local. Do not substitute a BF16 checkpoint component across sources silently.

## Reproduce

Use an isolated build from the [parent instructions](../README.md) with Ninja,
Python 3.14, NumPy 2.3.5 and OpenBLAS. Use a new empty private scratch mount
at /screen, separate from this checkout. Allow about 4 GiB. No model weights
are in this kit. The scripts use HTTPS byte ranges and require access to the
pinned public repositories. Leave Python assertions enabled. Run inside the
existing hardware lease with only the allocated GPU visible to the harness.
Set KIT to this directory, SRC and BUILD to the patched standalone source and
its build, RADIANCE_HOME to its isolated plugin installation. The screen linked
the same libraries as rad-convert using the generated Ninja link line.

```bash
set -euo pipefail
cd /screen
mkdir inputs decoded exact
python3 "$KIT/meta.py"
python3 "$KIT/get.py"
python3 "$KIT/grams.py"
python3 "$KIT/prepare.py" > prep.log
python3 "$KIT/expert.py" > expert.log
sha256sum -c --quiet "$KIT/inputs.sha256"
(
 cd "$BUILD"
 libs=$(sed -n '/^build .*rad-convert: .*LINKER/,+5s/^  LINK_LIBRARIES = //p' build.ninja)
 test -n "$libs"
 g++ -O2 -std=c++20 -I"$SRC/tests" -I"$SRC/core" -I"$SRC/abi" \
   -I"$BUILD/rad_include" -I"$SRC/vendor" "$KIT/screen.cpp" $libs -o /screen/screen
)
export RAD_LQ_LAPACK=1 RAD_IQR_STATS=1 RAD_IQR_SHARED_GRAM=1 RAD_IQR_SPLIT=96
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3
head -6 tasks | ./screen > pilot.out 2>pilot.err
sed -n '7,108p' tasks | ./screen > panel.out 2>panel.err
tail -n+109 tasks | ./screen > extra.out 2>extra.err
cp individual/*.bin cal/
grep ffn_down tasks | sed 's@decoded/@exact/@' | ./screen > down.out 2>down.err
sha256sum -c --quiet "$KIT/outputs.sha256"
OPENBLAS_NUM_THREADS=5 python3 "$KIT/score.py"
OPENBLAS_NUM_THREADS=4 python3 "$KIT/individual.py"
python3 "$KIT/summary.py"
```

The two calibration stages must run in order. Use fresh scratch for a rerun.
The recorded plugin SHA-256 is f1f59f82edfb1f9d893947049427348f59397be5281ebe4013503061842bdae3.
Input receipts cover the selected raw tensors, indexes, configs and calibration
files. Output receipts cover the decoded FP32 arrays. CPU rescoring with four
threads changed individual floating-point ratios by at most 1.4e-17. All table
values were unchanged. Run `python3 check_screen.py` here for offline grid and
table checks. Run `python3 summary.py` here to inspect all 24 rows.
