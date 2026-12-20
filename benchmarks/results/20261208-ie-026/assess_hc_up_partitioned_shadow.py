"""Check repeated authenticated shadow outputs across both ranks and geometries."""

import argparse
import json
from pathlib import Path
import re

from hc_up_partitioned_shadow import WEIGHTS


def assess(root, site, require_words=False):
    word_reference = None
    reference = None
    focal_operand = None
    schedule = None
    summary = []
    for rank in (0, 1):
        prefix = f"hc-up-partitioned-shadow-{site}-rank{rank}-"
        files = sorted(root.glob(prefix + "*.json"))
        if len(files) not in (5, 6) or any(path.name != f"{prefix}{i}.json" for i, path in enumerate(files)):
            raise ValueError("missing, duplicate or extra HC-up shadow events")
        records = [json.loads(path.read_text()) for path in files]
        rows = [r["rows"] for r in records]
        if (rows[:3] != [2164] * 3 or rows[3:].count(2292) < 2
                or (schedule is not None and rows != schedule)):
            raise ValueError("HC-up shadow missed matched grouped geometry or TP rank schedule")
        schedule = rows
        for record in records:
            if (record["site"] != site or record["rank"] != rank or record["weight_sha256"] != WEIGHTS[site]
                    or record["focal_span"] != 2164 or (record["rows"], record["focal_start"]) not in
                    {(2164, 0), (2292, 128)}):
                raise ValueError("invalid HC-up shadow descriptor")
            for key in ("candidate_focal_sha256", "packed_input_sha256", "focal_input_sha256", "stock_packed_gate_sha256",
                        "stock_focal_gate_sha256", "historical_repaired_focal_sha256"):
                if not re.fullmatch(r"[0-9a-f]{64}", record[key]):
                    raise ValueError(f"invalid receipt digest: {key}")
            if focal_operand is not None and record["focal_input_sha256"] != focal_operand:
                raise ValueError("HC-up shadow changed focal operand")
            focal_operand = record["focal_input_sha256"]
            candidate = record["candidate_focal_sha256"]
            if require_words:
                from hc_up_witness_words import LIVE_DIGEST, MANIFEST_DIGEST, authenticated_words, classify
                if (site != "layer2-attention" or candidate != LIVE_DIGEST
                        or record.get("witness_manifest_sha256") != MANIFEST_DIGEST):
                    raise ValueError("missing digest-bound HC-up candidate words")
                plan = (root / f"hc-up-{site}-plan-rank-{rank}.json").read_bytes()
                w = authenticated_words(rank, plan)
                readings = record["candidate_words"]
                checked = classify(w, [v["stock"] for v in readings], [v["candidate"] for v in readings])
                if readings != checked or (word_reference is not None and checked != word_reference):
                    raise ValueError("inconsistent HC-up candidate words")
                word_reference = checked
            if reference is not None and candidate != reference:
                raise ValueError("HC-up shadow differs across repeats, ranks or geometry")
            reference = candidate
        summary.append({"rank": rank, "rows": rows, "historical_repair_agreement":
                        [r["candidate_focal_sha256"] == r["historical_repaired_focal_sha256"] for r in records]})
    result = {"site": site, "candidate_focal_sha256": reference, "observations": summary}
    if require_words:
        result["candidate_words"] = word_reference
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("site", choices=WEIGHTS)
    parser.add_argument("--require-words", action="store_true")
    args = parser.parse_args()
    print(json.dumps(assess(args.observations, args.site, args.require_words), indent=2))
