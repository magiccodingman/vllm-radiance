"""Summarize the bounded screen against the preserved FP64 diagnostic."""
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "20261207-rad-dot-hccand-011"))
from assess_hccand import main as assess
from assess_timestamp import collect, load_rows


def timings(records, previous):
    old = {(a["site"], a["m"], a["rank"]): a for a in previous}
    results = []
    for a in records:
        s = (a["site"], a["m"], a["rank"])
        b = old[s]
        if b["focal"]["stock_sha256"] != a["focal"]["stock_sha256"]:
            raise ValueError("stock comparison fingerprint drifted")
        current = median(a["candidate_ms"]) if a["candidate_ms"] else None
        results.append({"site": s[0], "m": s[1], "rank": s[2], "fp32_ms": current,
                        "stock_ms": median(a["stock_ms"]) if a["stock_ms"] else None,
                        "prior_fp64_ms": median(b["candidate_ms"])})
    return results


if __name__ == "__main__":
    run, ts, oracle, hc4, family, fp64 = map(Path, sys.argv[1:])
    result = assess(run, ts, oracle, hc4, family)
    root = run / "target"
    raw = [load_rows(root / "evidence" / name) for name in
           ("raw-logits.jsonl", "head-input-rank-0.jsonl", "head-input-rank-1.jsonl")]
    prior = json.loads(ts.read_text())["traces"]
    result["probe_off_fidelity"] = {
        f"{mode}-{i}": collect(root, f"{mode}-{i}", raw) == prior[f"target-{mode}"][i]
        for mode in ("solo", "mixed") for i in range(2)
        if result["driver_exits"].get(f"{mode}-{i}") == 0
    }
    if len(result["driver_exits"]) < 8 or any(result["driver_exits"].values()):
        result["prior_family_assessment_exact"] = None
    result["timings"] = timings(result["records"], json.loads(fp64.read_text())["records"])
    print(json.dumps(result, indent=2))
