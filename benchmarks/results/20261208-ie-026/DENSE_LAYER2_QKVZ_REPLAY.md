# Layer 2 QKVZ replay after full-span HyperConnection correction

The prior operand capture `ie026-a12-layer2-qkvz-operands-PCliiaCA` cannot qualify the trajectory in `ie026-a12-dense-layer2-attention-candidate-hgt7SqIf`. In each TP rank, 16 of 34 focal blocks changed between the prior native GDN input and the dense attention input on all three M2164 waves and both M2292 waves. Block 0 changed from `15a591f68e4809e3e2ecb6ec3ae49e32f10a46ae9e4775696776a183ad1b424e` to `38317fbed8e3a4bd11b9a4f597bf0cb7068ee1ea0fde9f2158cfc2e75711f519`. All dense solo and mixed focal input blocks now agree, while all 34 attention output blocks still differ. The independent M2168 bypass retains the historical focal input. This localizes the remaining difference to the attention region. QKVZ causality remains to be tested.

## Capture and replay gate

1. Start from the frozen **dense candidate**. Keep its intervention, workload, and endpoint fidelity checks. Enable only the existing passive layer-2 native GDN input, QKVZ output and weight capture. Preserve full rows, including peer rows, separately on both ranks in private scratch. Do not attach an old QKVZ substitution plan.
2. Require the six waves in order, M2164 three times, M2168 once, M2292 twice. For the 2164 focal rows require offsets 0, 0, 0, 4, 128, 128. Require all 34 contiguous history blocks (64 rows except final 52) of the new native BF16 input to equal the frozen dense attention input **in every wave on both ranks**. Verify the raw input and native QKVZ output hashes against the capture, rank, shape, strides, and retained layout. Verify peer prefixes and the full mixed geometry before timed or native replay. Stop on missing observations or mismatched controls.
3. Verify the rank-local weight digests against the historical rank 0 and 1 values, respectively `e0838b10900d048e3efd9f1e4ca4dc1297292ecc8b3076fc02115cfdf674792a` and `727a079c0040fe13fab6f1ad6a453b2a1fcb8d32e1e84ebdaab7099d31e1e8f4`. Require replay of the unchanged native operator to reproduce each newly observed native output before testing a candidate.
4. Reuse the certified tiled QKVZ implementation and the independently bounded FP64 plus integer fallback verifier on the **new** BF16 input and actual rank-specific weights. Compare all focal output words at both geometries, preserve the bypass and original stock results, and record resource costs. Qualify a live intervention only after the new independent dense reference and the native replay agree with their respective controls.

The old QKVZ certificate, thresholds, implementation, and capture utilities are useful methods. The old candidate output digest and sparse affected-cell list apply to the old operand. Even bitwise QKVZ parity would still require a downstream attention and full-logit check.

## Preparing and checking the retained tensors

From this results directory, run the CPU controls before reserving the GPUs:

```bash
python3 -m unittest discover -s . -p 'test_dense_qkvz*.py' -v
python3 stage_dense_qkvz_retention.py "$frozen_observer" "$new_staged_observer"
```

Supply the observer from the frozen experiment and a fresh destination path. Save both source hashes in the run manifest. The staged observer activates retention only with the `qsa-layer2-dense-qkvz-raw-enabled` marker. Both TP ranks together can write 484,311,040 bytes of tensor payload. Keep the 1 GiB scratch reserve in addition to that payload. After the run, use `python3 assess_dense_qkvz_input.py "$capture_root"` to verify the six input waves. Output and weight verification, unchanged native replay, and the independent numerical comparison are separate required steps. Keep raw tensors in the private run directory.

The first full-retention attempt, `ie026-a12-dense-layer2-qkvz-capture-uma9gnxU`, retained three solo QKVZ outputs on each TP rank. The first grouped request ran with 2,164 rows instead of the frozen 2,168-row bypass geometry. The observer rejected it and the client saw HTTP 500. The six partial output files are diagnostic evidence only. Use a fresh capture directory for a matched retry and retain the original sequence and bypass checks. The partial panel cannot establish a solo-versus-grouped numerical result.

Retry `8UQmzgyp` reproduced the same fourth-wave rejection. Its scheduler receipt records only the focal request, 2,164 scheduled tokens, zero cached requests and no scheduled drafts. The experimental endpoint subsequently returned HTTP 200 and completed a four-chunk stream with one finish event. Client-side synchronized submission and the historical 12-second inter-group delay do not guarantee server-side co-scheduling. For the next diagnostic, hold the prepared focal request until the server observes admission of the peer prefill. Record admission and release separately. Accept the resulting capture only against the original wave geometry, input, bypass, peer and wire checks.

The peer-first run `LQHB5qbf` reached all six frozen geometries on both ranks. For the 2,168-row bypass, an independent comparison with the archived native input `PCliiaCA` found that each of the first four peer rows had different bytes, while the remaining 2,164 focal rows had the same SHA-256, `e088f6ddac3ac6d51b873b65137ae31b3ed9a2f5ddec49267e6657d35c4de6a8` on rank 0. The four peer row hashes agreed across ranks within each run. Separately, the frozen dense candidate comparison found changed packed-before and packed-after digests on both ranks for wave 3 and a changed grouped response. The other five responses matched. Keep these two comparisons distinct: the raw input archive and the dense candidate are different historical sources. Retain the failed bypass as evidence and require peer history as well as batch shape for the next matched capture.
