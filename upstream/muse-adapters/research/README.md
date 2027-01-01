# Reconstructing the candidate set

These are research tools. A verified payload and the binder suffice for inference.
Use immutable, trusted inputs and fresh output paths. Paths in the encoding recipe
are inside the converter container. No base checkpoint is edited in place.

1. Decode the pinned original INT4 checkpoint (`a40eef960bfbb0afd41ced4ba1fc168f46d968bf`)
   as in the [QAD conversion workflow](../../qad-iqr/README.md). This yields the
   12-shard **decoded INT4** working copy identified by `INT4-unpacked.json`.
   Do not substitute the separately released BF16 model.
2. Obtain the native Trial 535 adapter from the [original repository](https://huggingface.co/magiccodingman/Muse-Glimmer-1.5-30B-INT4-QAD-Uncensored-Adapter).
   Prepare a private tree with the following command. This version copies
   the tree and checks every original shard before replacing the 36 named
   weight arrays with their decoded Trial values. Allow about 56 GiB of scratch.

   ```sh
   python3 prepare.py "$NATIVE_ADAPTER" "$INT4_UNPACKED" "$NEW_TREE"
   ```

3. Use the existing calibrated INT4 attention-output tensors from the original
   edited Efficient artifact and its FFN-down choices as the historical donor.
   The original donor has 18 five-bit attention outputs, 16 four-bit and two
   five-bit FFN-down projections. Its **file hash** is pinned in
   `compose_trial.py`. The original adapter package's Efficient patch plus
   the exact original full model can reconstruct this donor. The historical
   patch alone has no portable encoding directory.
4. Generate only the missing alternate down projections with
   [the split converter](../../qad-iqr/SOURCE_COMPARISON.md) on a dedicated,
   explicitly selected GPU. Mount the private tree at `/lab/src`, the
   original INT4-full calibration at `/lab/calibration/INT4-full` and this
   recipe directory at `/lab/recipes`, all read-only. Use a fresh writable
   `/models`. Check that the calibration input hash is
   `ccbbc684c2a9dc2c37b1ba8a6abfa9d3cebd26599723ef8a2612fe7e841b0c4d`
   (128 × 1024) and the calibration complete.json hash is
   `062d2f2d8d176af50858f10850a6642b0393c45280661e370221d3241997333c`.
   Set RADIANCE_HOME to the pinned runtime resources. Run
   `sh /lab/recipes/encode.sh`. Require successful exit, 18 quantizations
   and a closed journal. Calibration uses standard INT4 activations rather
   than newly tuned Trial activations. The reused historical projections
   retain their original calibration. Converter and libquant SHA-256:

   ```text
   019ba3f10263bdf6ee56ec68589ad220be6da83e62a595e6444657b945b0d1d1
   f1f59f82edfb1f9d893947049427348f59397be5281ebe4013503061842bdae3
   ```

5. Assemble the three weight-only replay models and their payloads on CPU.
   Use the priced-block full and text artifacts from the [fidelity campaign](../../qad-iqr/fidelity/README.md).
   The research composer requires the exact historical inputs. It preserves
   untouched weights and the base tokenizer, independent of donor offsets.

   ```sh
   python3 compose_trial.py "$BUNDLE" "$TEXT" "$OLD_EDITED_FULL" \
     "$COMPLEMENT" "$NEW_RESULTS" --complement-sha256 "$PIN"
   ```

The three trials respectively use the original allocation, five bits on
all 36 matrices, and five-bit attention with four-bit FFN down. The rest
of each text backbone is byte-identical. Reproductions with changed
digests are new experimental candidates. Do not edit the published
registry merely to bypass a digest mismatch.
