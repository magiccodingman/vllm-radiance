"""Verify the staged held-out head result through the original raw-logit gate."""

import argparse
import hashlib
import json
from pathlib import Path

from assess_heldout_qsa7_candidate import assess as assess_candidate
from assess_successor_stock_holdout import read


def assess(root, stock, arithmetic):
    report = assess_candidate(root, stock)
    baseline = read(arithmetic)
    observer = root / "panel-1/observer"
    manifest = (observer / "heldout-vocabulary-reference.seal").read_bytes()
    seal = (observer / "target-heldout-vocabulary-apply").read_text().strip()
    if hashlib.sha256(manifest).hexdigest() != seal:
        raise ValueError("held-out vocabulary manifest lost custody")
    cells = json.loads(manifest)
    for rank, arm in report["ranks"].items():
        previous = baseline["ranks"][str(rank)]
        head = previous["head_arithmetic"]
        expected = head["reference_sha256"]
        if cells[str(rank)]["reference_sha256"] != expected:
            raise ValueError("live manifest differs from the independent vocabulary certificate")
        for case, control, boundaries in zip(arm["receipts"], previous["receipts"],
                                              previous["final_boundaries"], strict=True):
            if any(case[key] != control[key] for key in
                   ("step", "slot", "rows", "rank", "output_sha256", "peers_exact")):
                raise ValueError("live vocabulary candidate changed a held-out placement")
            step = case["step"]
            for site, hashes in boundaries.items():
                if read(observer / f"heldout-{site}-rank-{rank}-step-{step:03}.json")["sha256"] != hashes:
                    raise ValueError(f"live head path changed the stock boundary {site}")
            result = read(observer / f"heldout-vocabulary-apply-rank-{rank}-step-{step:03}.json")
            if (any(result[key] != case[key] for key in ("step", "slot", "rows", "rank"))
                    or result["output_sha256"] != expected or not result["peers_exact"]):
                raise ValueError("live prepared vocabulary result or peers differ")
            case["vocabulary"] = result
        for trial in arm["comparisons"]:
            if trial["different_exit_count"] or not trial["accepted_wire_exact"]:
                raise ValueError("live head path changed the decoder or accepted wire")
    report["all_heldout_raw_target_logits_exact"] = all(
        case["raw_target_logits_exact"] for arm in report["ranks"].values()
        for case in arm["comparisons"]
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "stock", "arithmetic"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.root, args.stock, args.arithmetic), indent=2))
