"""Grade the rank-zero position-53 output projection intervention."""

import argparse
import json
from pathlib import Path

from assess_verifier_successor_hc_causal import compare, read
from assess_verifier_successor_layer2 import state
from assess_verifier_successor_mlp_causal import capture


def assess(solo, mixed, corrected, reference):
    results = {}
    row, = [x for cell in reference["cells"] if cell["rank"] == 0
            for x in cell["matched_input_evidence"] if x["position"] == 53]
    observer = corrected / "panel-3/observer"
    receipt = read(observer, "successor-gdn4-intervention-rank-0.json")
    if receipt != {"rank": 0, "step": 8, "position": 53, "other_rows_exact": True,
                   "canonical_sha256": row["canonical_sha256"]}:
        raise ValueError("rank-zero output intervention receipt failed")
    if (observer / "successor-gdn4-intervention-rank-1.json").exists():
        raise ValueError("output intervention escaped rank zero")
    for rank in (0, 1):
        a, b, c = capture(solo, rank, 5), capture(mixed, rank, 8), capture(corrected, rank, 8)
        if a[2] != b[2] or b[2] != c[2]:
            raise ValueError("focal scheduled input changed")
        if b[0].keys() != c[0].keys() or not c[0].keys() <= a[0].keys():
            raise ValueError("output intervention changed the capture scope")
        base = {key: a[0][key] for key in c[0]}
        initial, final = compare(base, b[0]), compare(base, c[0])
        for key in ("gdn4.qkvz_raw", "gdn4.z", "gdn4.conv", "gdn4.recurrent",
                    "gdn4.normalized", "gdn4.out_local"):
            if c[0][key] != b[0][key]:
                raise ValueError(f"output-only intervention changed stock upstream site {key}")
        left, right = state(mixed, rank, 8, layer=4), state(corrected, rank, 8, layer=4)
        if any(left[key] != right[key] for key in ("convolution_sha256", "recurrent_sha256")):
            raise ValueError("output-only intervention changed incoming GDN state")
        if initial["exit.04.block"] != [53] or any(final[f"exit.{i:02d}.block"] for i in range(4)):
            raise ValueError("the certified intervention lost the frozen block-four frontier")
        results[rank] = {
            "stock_mixed_differences_from_solo": initial,
            "corrected_mixed_differences_from_solo": final,
            "raw_target_logits_match_solo": a[1]["hashes"]["target_logits"] == c[1]["hashes"]["target_logits"],
        }
    for wave in ("off-before", "off-after"):
        for suffix in (".json", "-positions.json"):
            rel = f"panel-3/{wave}{suffix}"
            if (mixed / rel).read_bytes() != (corrected / rel).read_bytes():
                raise ValueError("observer-off wire changed")
    restored = read(corrected, "restored-stream.json")
    if not all(restored[field] for field in ("done", "content_chunks", "finish_events")):
        raise ValueError("missing endpoint restoration smoke")
    return {"ranks": results, "intervention": receipt, "restored_stream": restored}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("solo", "mixed", "corrected", "reference"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.solo, args.mixed, args.corrected,
                            json.loads(args.reference.read_text())), indent=2))
