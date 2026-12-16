"""Find the first block-one mismatch after the two certified block-zero repairs."""

import argparse
import json
from pathlib import Path

from assess_heldout_dictionary_gdn import PLACEMENTS
from assess_heldout_dictionary_gdn_candidate import fingerprint
from assess_heldout_dictionary_hc_candidate import assess as assess_hc
from assess_successor_stock_holdout import read

STAGES = (
    "layer1.carried_residual", "layer1.carried_block", "layer1.carried_injection",
    "ple1.before", "ple1.embedding", "ple1.packed_kv", "ple1.key", "ple1.value",
    "ple1.gated", "ple1.conv_input", "ple1.after", "layer1.attention_input",
    "gdn1.qkv", "gdn1.a", "gdn1.b", "gdn1.conv", "gdn1.recurrent", "gdn1.z",
    "gdn1.normalized", "gdn1.out_local", "gdn1.out_reduced", "layer1.attention_result",
    "hc1.residual_in", "hc1.block_in", "hc1.injection_in", "hc1.residual_out",
    "hc1.norm", "hc1.down", "hc1.up", "layer1.mlp_input", "exit.01.block",
)
REQUIRED = {
    "layer1.carried_residual", "layer1.carried_block", "layer1.carried_injection",
    "ple1.before", "ple1.embedding", "ple1.packed_kv", "ple1.key", "ple1.value",
    "ple1.gated", "ple1.conv_input", "ple1.after", "layer1.attention_input",
    "layer1.attention_result", "layer1.mlp_input", "exit.01.block",
}


def assess(root, stock, gdn, hc, predecessor):
    report = assess_hc(root, stock, gdn, hc)
    if json.loads(json.dumps(report["ranks"])) != read(predecessor)["ranks"]:
        raise ValueError("block-one observer changed the sealed predecessor result")
    return trace_block_one(root, report)


def trace_block_one(root, report, *, placements=PLACEMENTS):
    observer = root / "panel-1/observer"
    report["block_one"] = {}
    for rank in (0, 1):
        frames = []
        for step, slot, rows in placements:
            fingerprints = {
                site: fingerprint(observer, rank, step, slot, site)
                for site in STAGES
                if (observer / f"heldout-{site}-rank-{rank}-step-{step:03}.json").is_file()
            }
            if not REQUIRED <= fingerprints.keys():
                raise ValueError(f"incomplete block-one boundary trace: {sorted(REQUIRED - fingerprints.keys())}")
            frames.append(dict(step=step, slot=slot, rows=rows, fingerprints=fingerprints))
        solo = frames[0]["fingerprints"]
        for case in frames[1:]:
            other = case["fingerprints"]
            if other.keys() != solo.keys():
                raise ValueError("block-one boundary coverage changed across placements")
            case["differences"] = [{
                "site": site, "positions": [
                    46 + i for i, (left, right) in enumerate(zip(solo[site], other[site], strict=True))
                    if left != right
                ],
            } for site in STAGES if site in solo and solo[site] != other[site]]
        report["block_one"][rank] = frames
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "stock", "gdn", "hc", "predecessor"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.root, args.stock, args.gdn, args.hc, args.predecessor), indent=2))
