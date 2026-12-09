"""Summarize exact focal gates and the first remaining layer boundary."""
import json
from pathlib import Path
import sys

from assess_focal import compare, stages
from assess_integration import collect, controls, load_rows, peer

MODES = ("family", "gate", "gate-repeat")


def evaluate(run):
    root = run / "target"
    captures = root / "captures"
    sites = json.loads((run / "shared-family.json").read_text())["manifest"]
    raw = [load_rows(root / "evidence" / name) for name in
           ("raw-logits.jsonl", "head-input-rank-0.jsonl", "head-input-rank-1.jsonl")]
    packs = {mode: {arm: collect(root, f"{arm}-{mode}-trace", raw)
                    for arm in ("solo", "mixed")} for mode in MODES}
    keys = {mode: peer(root, f"mixed-{mode}-trace", raw) for mode in MODES}
    out = dict(
        logits={mode: dict(solo_vs_mixed=controls(case["solo"], case["mixed"]),
                           mixed_vs_prior_solo=controls(packs["family"]["solo"], case["mixed"]))
                for mode, case in packs.items()},
        timestamp_repeat=packs["gate"] == packs["gate-repeat"],
        key_repeat=keys["gate"] == keys["gate-repeat"],
        key_unchanged_from_family=keys["gate"] == keys["family"],
        ranks={},
    )
    for rank in (0, 1):
        model = load_rows(captures / f"ie017-dispatch-rank{rank}.jsonl")
        gdn = load_rows(captures / f"ie017-gdn-rank{rank}.jsonl")
        report = {}
        for mode in MODES:
            arms = tuple(f"{arm}-{mode}-trace" for arm in ("solo", "mixed"))
            model_comparison = compare(*(stages(model, label) for label in arms))
            ordered = [stages(gdn, label) for label in arms]
            non_moe = [[r for r in arm if not r[1].startswith("moe-followon-")] for arm in ordered]
            observed = compare(*non_moe)
            moes = []
            for arm in ordered:
                subset = [(stage, digest) for _, stage, digest in arm if stage.startswith("moe-followon-")]
                keyed = dict(subset)
                if len(keyed) != len(set(subset)):
                    raise ValueError("inconsistent repeated MoE stage")
                moes.append(keyed)
            observed["moe_exact"] = {k: moes[0][k] == moes[1][k] for k in moes[0].keys() & moes[1].keys()}
            active = {}
            for label in arms if mode != "family" else ():
                data = {site: json.loads((captures / f"ie022-active-{site}-{label}-{rank}.json").read_text())
                        for site in sites}
                active[label] = dict(sites=len(data), mismatches=[site for site,x in data.items() if not x["exact"]],
                                     candidate_ms=sum(x["ms"] for x in data.values()))
            report[mode] = dict(first_boundary=next((x["stage"] for x in model_comparison["matches"]
                                                    if not x["exact"]), None),
                                layer7=observed, active=active)
        out["ranks"][rank] = report
    return out


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(sys.argv[1])), indent=2))
