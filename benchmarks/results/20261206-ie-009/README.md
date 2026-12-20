# IE-009 target-preserving dispatch

## Isolated primary result

Native stock reproduction uses the original IE-008 M1418/M2834 real peer
matrices and both rank-local BF16 QKV weights. Both original owner hashes
reproduced. hipBLASLt 1.4.1 exposes multiple runtime-local IDs for the
target macro-tile's full kernel symbol. An unpinned name-only query fails
closed. Explicit ID 107505 was admitted on both descriptors, with no
workspace allocation. Explicit stock-verifier ID 107586 was the positive
control at M2834 and rejected against the target symbol.

On each rank, explicit ID 107505 reproduced the complete M1418 stock
matrix. Its M2834 result matched the M1418 stock target for all 1417
owner rows with equal input. Reversing the two genuine verifier peer
groups kept all those rows exact. Two padded M1418 calls were an
independently tested fallback and also preserved every matching owner
row. The original unfixed rank-0 output differs from FP64-rounded BF16
in one element on each native stock geometry. The admitted candidate
preserves the declared stock target, including that rounding behavior.

The explicit native descriptor is NT in column-major hipBLASLt storage,
with row-major leading dimensions [2048,2048,4608], BF16 inputs/output,
FP32 accumulation and scale, alpha 1 and beta 0. No split-K override was
set. Actual kernels and grid-z values are retained in the receipt.
rocprofv3 measured median pin kernel duration around 0.444 ms for M2834;
the padded two-call policy measured about 0.48 ms on actual peers.
These are isolated kernel measurements without serving overhead. Do
not reuse the algorithm IDs on another image or descriptor.

## Bounded serving result

The candidate combined the admitted layer-7 QKV algorithm on verifier
M2834 with the previously measured verifier-only layer-3 output and
stock-M1 vocabulary controls. It used the original strict four-wave
natural gate and a fresh original target arm. The pin dispatched eight
times across the two ranks. The fresh target matched all eight original
outputs. Cross-mode parity fell from 4/8 to 1/8 and verifier repeatability
fell from 3/4 to 2/4, while target repeatability stayed 4/4. At the
first original request's position with an authoritative row comparison,
12298, several verifier traces had a top-two margin of zero. Three
other discrepancies lacked a unique native row for margin attribution.
The combined serving policy is rejected.

## Shared admission and portable boundaries

Use one runtime/descriptor registration keyed by the pinned SDK and
library identity, observed kernel, dtype, accumulation, layout, exact
geometry, and preserved target fingerprint. This is different from
general mathematical invariance. The experiment admits only one QKV
shape in serving. The layer-specific switch selects the witness; it
does not generalize the numerical contract to adjacent operators.

- QKV shares the policy test structure with the prior GDN and HC controls.
  Generic invariant and historical strided controls can preserve some
  HC rows but change stock GDN values on others. Their geometry and
  role evidence remains separate in IE-006, so the QKV ID is inadmissible
  for those matrices.
- Layer-3 QSA output and vocabulary stock-M1 were previously tested together
  in IE-006 and left strict parity at 4/8. The current experiment adds the
  prefill QKV policy to those exact scopes; the results do not support
  globally pinning projection dispatch.
- Older Qwen4 resumed-prefill controls separately qualified routing and
  shared-expert differences on a different pinned image. Those are useful
  candidate fault boundaries only. Do not add them to the current serving
  profile without actual equal-input natural evidence.
- The IE-007 synthetic M2/M8 wvSplitK/SWMMAC pair is distinct from the
  present M1418/M2834 hipBLASLt case. Dense D7 source-pinned CPU and
  saved-artifact audit are ready for historical repairs off/on/shared-only.
  No full old-model serving was started.

## Cached public-image boundary

The untouched public image digest
`sha256:f0b1907a237ba8c7b62e537297ed8944944cb94c97496500107182318c57ad5a`
reported vLLM `0.35.0.dev0+g683f0b06219e.rocm100`, PyTorch
`2.13.0+rocm10.0.0`, HIP `7.15.26333`, and physical `gfx1201`.
With synchronous launch, PyTorch BF16 library matmul passed the exact M2
control. The subsequent vLLM skinny M2 hit invalid device kernel image.
M8 reported the same error in the same process and is not an independent
fresh-context observation. LLVM bundle inspection found only gfx950
objects in `_rocm_C.abi3.so` (37) and `_C_stable_libtorch.abi3.so` (31),
despite torch itself advertising gfx1201. This is evidence of a public
binary compatibility boundary. The public image did not execute the
seed-17 or seed-20 numerical witnesses.

## Downstream layer-8 capture and its control limit

The bounded capture recovered both ranks' layer-8 convolution and recurrent
state for the exact logical owner at position 10880. The owner spans
1417 scheduled tokens in each captured run. Both state hashes differ on
both ranks. The data also show equal layer-7 attention input on both
ranks, differing rank-0 QKV, and differing rank-1 output projection despite
equal rank-1 projection input. The latter is a useful independent
projection lead and still requires matched isolated replay.

The width-three probe preserved its probe-off outputs, schedule and raw
verifier rows. The target probe changed scheduling geometry and wire
outputs. The uncaptured owner had one co-scheduled decode row (M1418);
the captured owner had 1417 co-scheduled prefill rows (M2834).
Consequently this capture cannot establish that either mismatch survived a
target-preserving pin in the original M1418-versus-M2834 regime. Layer-8
state differences are downstream observations with already-differing
inputs. No independent GDN mechanism or causal state substitution is
claimed. Before any further serving override, use the frozen matched
projection controls and require exact capture-on/off prefill scheduling
plus output fidelity in both arms. Only consider layer-8 injection if
equal upstream inputs leave a reproducible unexplained state mismatch.

Two archived attempts exposed probe-only failures. A duplicated QKV tap
was removed and a strided singleton cache-slot view was materialized into
one native integer before capture. The maintained arena now handles the
singleton stride case in its regression suite.
