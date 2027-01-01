# Muse Glimmer 1.5 • Trial 535

The adapter replaces attention output and MLP down projections in layers 24–41.
These are 36 complete matrices. The native INT4 edit is the reference. A plain
LoRA add does not reproduce the original repacking and rounding.

## Choose a representation

- For **Radiance 2.14**, get the IQR payload matching the digest in
  [the registry](sharing/trial535.json). Use one download for all listed
  INT4-QAD IQR bases. Create one local binding per base. Different matrix
  encodings, file offsets and payload lengths are allowed. This does not
  extend compatibility to BF16, NVFP4 or future files with similar names.
- For a reader that requires **one complete RAD2**, export a merged copy.
  The unedited model and its assistant and media sections stay intact on disk.
- For **native INT4**, retain the original packed adapter or use the
  [lossless transport codec](compact/README.md) with the exact original
  checkpoint. Native and IQR payloads are distinct.

## Bind and verify

From this directory on Linux, use Python 3.11+ and trusted files. Pin this
repository revision and the registry independently of downloaded weights.
The destination must be fresh. Give each base its own immutable directory.

```sh
python3 sharing/trial535.py "$BASE" "$PAYLOAD" --bind "$BOUND"
python3 sharing/trial535.py "$BASE" "$BOUND" &&
  radiance --config "$PROFILE"
```

In the **edited** model entry set `model` to the verified base and
`weight-sidecar` to the verified bound file. Keep the standard entry free
of any sidecar. The example below shows the relevant keys only. Retain the
qualified Muse architecture, placement, tokenizer and scheduling settings
for both entries. Run the verification on the files actually named by the
profile. The verifier does not read the YAML or monitor later file changes.
Keep both files read-only. Radiance alone checks container size and tensor
compatibility but does not verify our digests. The two tested IQ3R bases have
identical lengths and different hashes.

```yaml
models:
  standard:
    model: /models/base.rad
    park: unload
  edited:
    model: /models/base.rad
    weight-sidecar: /models/trial535.bound.rad
    park: unload
groups:
  pair:
    exclusive: [standard, edited]
```

The exclusive group trades reload time for a one-model residency limit.
For concurrent use remove the group and budget two engines. Use distinct
model IDs and separate writable cache locations. Do not hot-swap files under
an existing engine. Drain and unload before changing a binding. To roll back,
use the unchanged standard entry and retire the edited profile and its caches.
See [loader semantics and ownership](sharing/README.md).

## Optional offline export

Requires NumPy and the adjacent `qad-iqr` tools from this checkout. Allow
space for one full model. Verification reads the complete files. It is an
offline preparation step.

```sh
python3 materialize.py "$BASE" "$BOUND" "$FRESH_RAD"
```

This regenerates the directory, plane locations, encoding table and tokenizer
offsets. It verifies the vocabulary, all payload hashes and pinned inputs
before linking the new RAD and a per-tensor JSON receipt into place. Use
the result on its own, without a second overlay.

## Tests

```sh
python3 -m unittest discover -s sharing
python3 -m unittest discover -s compact  # optional zstd executable
```

See [campaign evidence](RESULTS.md) for qualification scope and limitations.
