# Trial 535 as a Radiance 2.14 weight sidecar

**Scope.** This CPU-only utility packages already encoded, trusted replacements.
It does not train, quantize, calculate a difference or modify a running model.
Use it only with a validated pair from the same Muse INT4 QAD lineage. A hash
verifies file identity, not lineage, conversion quality or runtime compatibility.
Do not substitute a BF16 or NVFP4 conversion solely because the shapes match.

## Research binding only

For normal use follow the [pinned registry instructions](../README.md). The lower-level producer below trusts the two provided digests and does not consult the registry.

Use Python 3.11+ on Linux. Supply trusted SHA-256 values for the **entire**
base and edited files, including any vision and draft sections. Run from
this directory. The donor may be a full edited RAD2 file or a compatible
36-entry sidecar with the already calibrated projections. Only the 36 entries
are extracted. Use a fresh destination on a filesystem supporting hard links.

```sh
python3 -m unittest test_sidecar
python3 sidecar.py "$BASE" "$EDITED" "$OUT" \
  --base-sha256 "$BASE_SHA" --edited-sha256 "$EDITED_SHA"
```

The base stays intact. The file is published after the output is reopened,
its structure checked and its digest computed. The CLI prints the new hash.
Pin that hash alongside the exact base digest and verify both immediately before
launch on read-only storage. Always use a distinct, immutable path and a fresh
engine per binding. Regenerate on any base change. Reusing an edited sidecar as
the input to this command still requires a validated combination and trusted
digests. It copies the encoded payload without recalibration. One distribution
can therefore create multiple locally bound sidecars when the same encodings
have been qualified for each target.

The binding carries the original **file size** (`sidecar.container_bytes`),
entry count and two provenance hashes in RAD metadata. The native loader
checks the file size but **does not enforce those hashes**. Two unrelated
bases can have exactly the same length. Keep this verification outside the
engine. Do not use sidecar loading to bypass a model compatibility check.

## How to use it

Add this model-local field to the *edited* entry of an isolated, otherwise
qualified fleet YAML. Its `model` path remains the pristine base. Give the
standard and edited configurations distinct engine names. Never route them
as aliases or pooled members of one interchangeable model.

```yaml
weight-sidecar: /absolute/path/to/bound.rad
```

The edited matrices must be in engine pools. The native loader rejects
mapped and disk placement for those matrices. Unmodified vision tensors
can remain on their ordinary disk tier. Reserve startup staging memory. Check
the loader report for 36 replaced entries and the actual per-rank loads. Confirm
matched greedy outputs against the offline merged file, then exercise TP1,
TP2, interleaving, warm returns and a cold reload before using a new recipe.

A low-memory *alternative* for deployments that tolerate cold switching is
to configure `park: unload` for each model, remove pins and together policies,
and add this top-level group under the fleet config. It gives up simultaneous
residency. Do not assume zero switch latency or uninterrupted prefix reuse.

```yaml
groups:
  personalities:
    exclusive: [standard, edited]
```

## What is shared

One copy of the base on disk suffices. In a single loaded edited engine,
the selected projections replace the base entries before declaration. Their
file bytes can differ because the runtime reads the replacement descriptor.
Do not estimate VRAM by simply summing the base and sidecar lengths. Host
staging, selected resident layouts, TP sharding, cache and graph allocations
are separate costs.

Two simultaneously resident engines still own **separate** GPU allocations.
No inference throughput, GPU memory savings across live aliases or switch
latency follow from the container tests. The stock LoRA live merge path
operates on supported plain weights, not these packed trellis projections.

### Why a cross-engine pointer swap is unsafe

Inspected standalone Radiance commit
`9de96b5faed138c869a36611e8f269d229454c4c` (2.14, ABI 54).

* `core/engine_bringup.cpp:911–1016` selects a named sidecar entry before
  declaration and checks architecture, binding, rank, shape and encoding.
  `core/engine_load.cpp:1848–1905,2076,2271` computes rank shares, loads the
  sidecar through staging and uses it again for refill.
* `core/place/mover.cpp:231–256,606–622,860` assigns aligned offsets within
  an engine-owned static pool. `core/engine_load.cpp:1796–1824` verifies
  destination ranges before copying. Repointing a slot to a foreign engine
  bypasses ownership or overwrites a still-live shared weight.
* `core/engine.cpp:248,423` gives each engine an owner used for paging.
  `core/fleet/fleet.cpp:468,1062–1087` tracks engine residency and charges
  memory by owner. Parking or unloading one alias must never strand the other.
  The per-rank host tower sharing path in `core/place/mover.cpp` does not
  implement cross-engine GPU lifetime.
* `core/runtime/residency.h` caches addresses and generations. Changing a
  pointer during requests risks stale bindings in recorded work. The current
  sidecar path builds separate engine instances and never switches live slots.

A future concurrent implementation should first restrict scope to static
immutable GPU units, charge a dedicated fleet owner once per device, and
match full post-layout identity including source digest, model and plugin
revisions, encoding, selected planes, TP rank/device and shard geometry.
Publish only after copies complete. Reference-count through graph completion
and pin the shared pool until the last borrower exits. Keep mutable state,
KV and graph bindings per logical model. Fail closed for unsupported paging,
in-place merges or mutable layouts. Exercise both unload orders, cancellation,
reload failure, alias alternation and concurrent matched requests. A loader
change alone cannot guarantee these properties.

## Test boundaries

Synthetic tests cover offset changes, differing payload lengths, digest
mismatch, shape mismatch, invalid plane spans and overwrite refusal. A
read-only CPU check on the six refreshed INT4 tiers and priced-block IQ3R
resolved all 36 logical entries from the earlier calibrated Trial 535 donor.
For priced-block the affected file entries totaled 1,513,393,776 bytes and
the earlier donor entries 1,546,620,528 bytes. The upstream CPU
`RadFile::open` parser accepted the generated priced-block sidecar header
with sparse stand-in payloads. This verifies structural compatibility only.
