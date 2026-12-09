# QSA-PIECEWISE-WIDTH-001 · Captured score matrix truncation

**Status.** Reproduced on the pinned Qwen4 AMD MXFP4 TP2 research image
with split PIECEWISE prefill and FULL decode. A guarded candidate passed
the retained panel. Packaged and broader serving qualification remain open.

The first measured difference appears at layer 3's selected token
indices. Tail Q and the previously measured projection outputs agree
before selection. The [negative control](../../benchmarks/results/20261207-ie-025/qsa-long-piecewise-selector-width.json)
shows 45 scored columns for 3,075–3,077 visible compressed groups. The
first 45 keys and scores agree exactly. Earlier short-context smoke
succeeded despite this long-prefix failure.

The [live-metadata candidate](../../benchmarks/results/20261207-ie-025/qsa-long-piecewise-live-metadata-repair.json)
keeps the surrounding graph and reads the QSA transaction's host
metadata through a breakable-graph eager boundary. The host reports
12,304 or 12,309 tokens at replay, yielding 3,076 or 3,078 score
columns. The selector then matches all visible compressed keys and
scores, all six wire outcomes, and all 144 captured verifier fingerprints
against the eager control. No new canonical K substitution was enabled.

Apply the [diagnostic patch](../../benchmarks/results/20261207-ie-025/qsa-piecewise-live-metadata.patch)
to the pinned observer context and run the matched long-prefix panel.
Use `assess_qsa_piecewise_metadata_repair.py EAGER CANDIDATE PASSIVE_EAGER`
to check the mode, full visible selector coverage, and committed
verifier surfaces. The first attempt decorated the registered custom
op directly and failed schema inference. The retained patch preserves
registered annotations and delegates to an internal breakable callback.

Future qualification needs matched eager/FULL checks on the packaged
candidate, recent and competing contexts, and the latency cost of an
eager boundary at QSA layers. A smaller graph-safe metadata strategy
may avoid that cost. The layer-11 ownership candidate remains separate.

The [matched latency panel](../../benchmarks/results/20261207-ie-025/qsa-long-piecewise-live-metadata-latency.json)
uses the same live-QSA boundary in both modes. The corrected PIECEWISE
forward takes about 15–16% less time on the retained long-prefix waves,
with all timed wire responses exact. This leaves the boundary's
standalone cost and other serving profiles open.
