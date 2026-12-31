"""Condense independent recordings. Do not mix calibration or development with held-out scores."""

import json
import sys
from pathlib import Path
from statistics import mean


def summary(path):
    raw = json.loads(path.read_text())
    manifest = json.loads(Path(__file__).with_name("quality_manifest.json").read_text())
    split = "validation" if path.stem == "heldout" else path.stem
    if (
        raw["corpus_sha256"] != manifest["splits"][split]["sha256"]
        or raw["tokenizer_sha256"] != manifest["tokenizer_sha256"]
    ):
        raise ValueError(f"Unexpected corpus or tokenizer for {split}")
    group = raw["groups"]["answer"]

    def per_topic(rows):
        pairs = [
            next(
                p
                for p in q["pairs"]
                if p["ref"].endswith("_int8.kl") and p["test"].endswith("_gi2.kl")
            )
            for q in rows
        ]
        n = sum(r["rows"] for r in rows)
        diffs = [p["delta_nll"] for p in pairs]
        return {
            "documents": len(rows),
            "positions": n,
            "disagreements": n - sum(p["top1_matches"] for p in pairs),
            "mean_document_kl": mean(p["mean_kl"] for p in pairs),
            "worst_document_kl": max(p["mean_kl"] for p in pairs),
            "delta_nll_macro": mean(diffs),
            "better": sum(x < 0 for x in diffs),
            "worse": sum(x > 0 for x in diffs),
            "leave_one_out_delta_range": [
                (sum(diffs) - extreme(diffs)) / (len(rows) - 1)
                for extreme in (max, min)
            ],
        }

    keep = {k: raw[k] for k in ["cache_sha256", "corpus_sha256", "tokenizer_sha256"]}
    keep["total"] = group["total"]
    if path.stem == "heldout":
        s = group["by_source"]
        keep["macro"] = per_topic(list(s.values()))
        keep["topics"] = {
            t: per_topic([v for k, v in s.items() if k.split(".")[0] == t])
            for t in sorted({k.split(".")[0] for k in s})
        }
    return keep


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    print(
        json.dumps(
            {
                k: summary(folder / (k + ".json"))
                for k in ["calibration", "development", "heldout"]
            },
            indent=2,
            allow_nan=False,
        )
    )
