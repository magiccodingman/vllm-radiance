# Matrix Hail Mary research preservation

[IE-026-A04](https://docs.google.com/document/d/1u0ZEz7WWAowp-TmziOEVWb6eOJ5nvDJHlZXYmazaUSI/edit)
requires the research corpus to survive independently of any production
decision. The [preservation manifest](mhm-preservation.json) maps all
146 source paths to preserved destinations and exact Git blob IDs.
The imported bytes are immutable reference evidence. If a maintained
runtime needs an adaptation, preserve the pinned original and document
the adapted source and qualification separately.

| Study | Preserved area | Status |
| --- | --- | --- |
| MHM-001 and MHM-002 | Exact and approximate BF16 projection arithmetic, reference oracles, geometry and negative evidence | Offline research and diagnostic baselines |
| MHM-003 | Prepared descriptor APIs, independent arithmetic and propagation checks | Explicit opt-in research |
| MHM-004 | Bounds, proof and examined certificate pipelines, graph/capacity observations | Historical where the signed width is present. Prefer the corrected snapshot for new evidence. |
| MHM-005 | Corrected K128, sparse, compact, wide/full-range references and exact packed quantized diagnostics | Opt-in research, with transfer and deferral tracked in the [disposition matrix](MHM005_TRANSFER.md) |

The original five draft heads form one first-parent research chain
above `6617040a39378f7e905134651bd50201549bf8f4`. The manifest
records the exact heads and associated pipeline IDs. It preserves the
final version of every changed path. The 65 research commits also retain
intermediate implementations, including rejected variants that were
subsequently modified in place. No path was deleted or renamed in that
research range. Recover any earlier implementation from its pinned
head with `git show REVISION:PATH`. The historical diagnostics index
is retained as [an exact copy](../diagnostics/MHM_PINNED_INDEX.md)
alongside the maintained index to avoid replacing intervening IE-026
documentation.

Use the [research catalog](../diagnostics/MATRIX_HAIL_MARY_PERFORMANCE_CATALOG.md)
for P01–P23 results, failed schedules and exact evidence paths. Use the
[prepared API guide](../diagnostics/MATRIX_HAIL_MARY_EXPERIMENTAL_BACKEND.md)
for descriptor, finite-input, rejection, allocation, stream and graph
contracts and the
[certificate proof](../diagnostics/MATRIX_HAIL_MARY_CERTIFIED_ARITHMETIC.md)
for range and rounding obligations. The preserved implementations
under `benchmarks/conformance/native` require the pinned
gfx1201 ROCm/Triton diagnostic stack and explicit GPU authorization.
The imported code adds no runtime activation. See the
[IE-026 qualification matrix](MODEL_QUALIFICATION.md) for evidence
from authentic model traces and the
[Radiance performance catalog](../diagnostics/RADIANCE_PERFORMANCE_CATALOG.md)
for matched versus isolated measurements.

Verify the import from the repository root.

```sh
python tools/verify_mhm_preservation.py
PYTHONPATH=benchmarks/conformance/src python -m pytest -q \
  benchmarks/conformance/tests/test_bf16_{backend_contract,dot_reference,lattice_certificate,rounding_screen,truncated_certificate}.py
```

The checked-in receipts contain sanitized results. Any raw authenticated
operands remain in their original private custody. A reviewer should
first accept the source and evidence preservation, then review shared
regression additions, then assess packaged dispatch and serving
qualification separately. The imports do not authorize a merge or
production policy change.

For final review, rerun the source-side audit against a Git object store
containing the five pinned MR heads.

```sh
python tools/verify_mhm_preservation.py --history-git-dir "$MHM_HISTORY_GIT_DIR"
```

The optional audit checks first-parent stage membership and ancestry,
enumerates the changed paths from the pinned source range, and verifies
each original blob before comparing the retained files. The ordinary
CPU check can run in shallow CI without the separate source history.
The IE-026 review audit fetched the five original MR refs and verified
65 first-parent commits and all 146 original path/blob mappings. An
intentionally omitted source path was rejected.

A clean archive of review revision
`5dbc8dacfceeda828f2068df9c408904b53360f7` repeated the 146-blob
and 65-commit source audit. The documented independent BF16 CPU test
selection passed 37 tests at
`2a64dc809cf083281d7ff7f2707fcfd05a2ac792`. These checks cover
preservation and the named CPU reference contracts. Hardware and
serving claims still require their matching runtime receipts.

The three BF16 research modules adapted for the qualified reusable
workspace and full-range diagnostic remain preserved under
`benchmarks/conformance/research_archive/mhm005/`. Their manifest
entries retain the original Git blob identities. The active modules
under `benchmarks/conformance/native/` contain the adaptations from
`67fd189f`, `d0f67c9f` and `e561f082`. The preservation check reads the original
archive bytes and does not substitute the active modules for that evidence.
