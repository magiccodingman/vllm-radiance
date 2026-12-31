# IQR conversion experiments on two R9700s
See the [Qwen4 routed expert source screen](qwen4/README.md) for BF16 and NVFP4 calibration results.
See [measurements and tradeoffs](RESULTS.md) before selecting settings.

This opt-in kit targets the standalone Radiance 2.14.0 converter at
[9de96b5](https://git.stilldeadco.de/radiance/radiance-ro/src/tag/v2.14.0).
It changes no production service or serving configuration.

## Building multiple recipes

Use Python 3.11 or later on a Linux host with a trusted private local cache.
Run inside your existing device lease. The operator controls device visibility,
RAM limits, scratch and free space. Use immutable, self-contained input directories
without symlinks. Put the converter, plugins and a lock file identifying the
external libraries, driver, container digest and device target in a dedicated
runtime tree. The executable is bin/rad-convert and the home is share/radiance.
An immutable site launcher in place of the executable must bind those exact
inputs, flags and runtime inside the container. Keep all outputs outside the
three input trees.

```sh
python3 family.py --source "$SOURCE" --runtime "$RUNTIME" \
  --calibration "$GRAMS" --cache "$CACHE" --gpus 0,1 \
  --setting quantization_config.quant_method=compressed-tensors \
  donor4.recipe donor3.recipe mixed.recipe
```

Provide the actual trained checkpoint view and its own calibration. The example
setting is for a reconstructed Muse view. Change it for other architectures.
The accepted recipes are a narrow GPTQ MAD trellis subset with explicit
`calib=$CALIB` and no external tables. Use the same calibration directory for
every rule. The wrapper sets CALIB. Pass the broad donors first. Each completed
artifact is a donor for later recipes. Stock 2.14 owns encoding, matching
quantizer options, shapes and expert slots, and assembling files through repeated
`--reuse`. Add `--reuse-only` on later invocations to reject missing weights.
Exact cache hits return the previous path without copying its bytes. Use
`--defer 'v.*'` and other explicit exclusions only to construct partial research
donors. Partial files are **not loadable models**.

The native matcher normalizes calibration paths and assumes the source is
unchanged. This wrapper adds a separate SHA-256 namespace for source,
calibration, runtime, arguments and numerical controls. A change to any input
tree invalidates the whole namespace. No automatic import of historical files.
Initial hashing is charged once. By default a local index memoizes content hashes
by device, inode, size, mtime and ctime including nanoseconds. Use `--rehash`
before distribution or after remounts, restores and filesystem changes. Never
trust arbitrary shared caches or writers. The lock serializes builds within a
cache. Keep inputs and receipts immutable during builds. The wrapper publishes
only after native success, no journal, RAD2 header/length checks and a second
input identity check. Failed jobs are disposable. Reruns reuse completed recipes.
Use direct rad-convert for independent long jobs requiring mid-file journal resume.
Do not cross ABI or numerical controls by copying receipts.

Run CPU contracts from the parent directory with
`python3 -m unittest discover -s . -p test_family.py`.

## Optional converter overlay

Use a clean archive of the pinned standalone source. Keep the build separate
from inference images. The overlay applies to conversion only. Stock devices,
journal syncs, pinned HIP staging, trellis seams, calibration values, arithmetic,
encoding and default scheduling remain intact. No new inference format.

```sh
kit=$PWD
pin=9de96b5faed138c869a36611e8f269d229454c4c
mkdir "$SRC"
git -C "$UPSTREAM" archive "$pin" | tar -x -C "$SRC"
(cd "$SRC" && git apply --check "$kit/convert.patch" && git apply "$kit/convert.patch")
cmake -S "$SRC" -B "$BUILD" -G Ninja -DRAD_WITH_HIP=ON \
  -DRAD_GPU_TARGETS=gfx1201 -DRAD_BUILD_TESTS=OFF -DRAD_WITH_FFMPEG=OFF \
  -DCMAKE_BUILD_TYPE=Release -DLQ_OPENBLAS="$OPENBLAS_SO"
cmake --build "$BUILD" -j6 --target rad-convert libquant
```

Use the same OpenBLAS and ROCm stack for both variants. In a **separate**
copy of the standalone installation, replace only bin/rad-convert from
the build's bin directory and share/radiance/quantizers/libquant.so from
radiance_home/quantizers. Check that the runtime actually selects these files.
Keep the original available as the control and rollback path.

* `RAD_IQR_LANES=6` or `4` changes the large-weight queue for two GPUs
  with only GPTQ trellis jobs there. Requires normal out-of-place journaling,
  without an explicit checkpoint stop. Each job can still use both devices.
  Extra workers increase concurrent workspace demand. Start with a bounded
  panel on each new architecture, especially with stacked experts, wide
  factors or different host memory. Stock uses two workers here.
* `RAD_IQR_SHARED_GRAM=1` lets the process-local factor cache share
  hard-linked rank-zero Gram files on an immutable local mount. The key still
  separates widths, rotation domains, damping and order. Extra ranks, parts,
  in-memory samples and explicit permutations fall back to native keys.
  This does not infer equality from shape or projection names.
* `RAD_IQR_SPLIT=96` assigns projections with fewer than 96 trellis runs
  to a single card in rotation. Stock divides projections at 32 runs.
  `16` is included for reproducing the early-split control. These counts
  refer to whole runs, never changes to the trained grid or trellis rows.
  Use only with the two-card conversion setup and memory headroom.
* Set `RAD_IQR_STATS=1` to log factor builds and cache hits. Times include
  waiting for other workers and overlap. Do not sum them as elapsed savings.

Unset the experimental variables and switch back to the original prefix to
roll back. Keep the runtime directories and their cache identities separate.

## Repeatable checks

```sh
tmp=$(mktemp -d)
c++ -std=c++17 -ffunction-sections -fdata-sections -I"$SRC/abi" -I"$SRC/libquant" \
  check_gram.cpp "$SRC/libquant/lq_hess.cpp" -Wl,--gc-sections -o "$tmp/test"
(cd "$tmp" && ./test)
# Only with two free GPUs, an existing lease and sufficient memory
SOURCE="$SOURCE" CALIB="$GRAMS" STOCK="$STOCK" TUNED="$TUNED" OUTPUT="$NEW_DIR" \
  bash panel.sh
```

The hardware script uses a reconstructed 52-layer Muse BF16 view, tokenizer,
chat template and existing calibration. It emits partial conversion probes in
a new directory. The stock and tuned 3-bit cases each reuse their corresponding
4-bit control. `compare.py` checks SHA-256 over the entire RAD2 file after
masking only the eleven-byte compiler date at the declared creator field.
All other bytes including the source identifier, options, directory, padding,
encoding, scale and code planes must match. Keep raw SHA-256 separately for
distribution. Do not apply this exception to other differences.

For CPU preflight, run the family command with `--index-only` in place of
the recipes. This primes the local index and verifies existing donors without
invoking the converter. Use the same paths and settings during conversion.
Paths are included in the cache key to preserve provenance on relocation.
The index can still avoid rehashing the same hard-linked files. Keep launcher
environment settings fixed, including anything supplied outside the runtime
tree. Do not infer compatibility from a filename or quantizer tag.
