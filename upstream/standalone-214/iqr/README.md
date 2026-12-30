# IQR conversion experiments on two R9700s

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
