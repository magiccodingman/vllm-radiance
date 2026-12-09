"""Verify frozen controls, GDN-only, and combined focal intervention."""
import json
from pathlib import Path
import sys

from assess_focal import compare, stages
from assess_integration import collect, controls, load_rows, peer


def main(run, prior, frozen):
    root = run / "target"
    files = ("raw-logits.jsonl", "head-input-rank-0.jsonl", "head-input-rank-1.jsonl")
    raw = [load_rows(root / "evidence" / file) for file in files]
    labels = ("stock", "candidate0", "gdn0", "combined0", "combined1")
    traces = {label: {arm: collect(root, f"{arm}-{label}-trace", raw)
                      for arm in ("solo", "mixed")} for label in labels}
    for arm in ("solo", "mixed"):
        if traces["stock"][arm] != frozen["traces"]["target-" + arm][0]:
            raise ValueError(f"frozen stock {arm} trace changed")
    if controls(traces["candidate0"]["solo"], traces["candidate0"]["mixed"]) != prior["timestamp_candidate_solo_vs_mixed"]:
        raise ValueError("HC-only control changed from IE-017")
    if controls(traces["stock"]["solo"], traces["candidate0"]["mixed"]) != prior["timestamp_candidate_vs_stock_solo"]:
        raise ValueError("stock control changed from IE-017")
    keys = {label: peer(root, f"mixed-{label}-trace", raw) for label in labels}
    if json.loads(json.dumps(keys["stock"])) != prior["key_mixed_positions"]["mixed-stock-trace"]:
        raise ValueError("original Key stock control changed")
    if json.loads(json.dumps(keys["candidate0"])) != prior["key_mixed_positions"]["mixed-candidate0-trace"]:
        raise ValueError("original Key HC-only control changed")
    ranks = {}
    for rank in range(2):
        model, gdn = [load_rows(root / "captures" / f"ie017-{kind}-rank{rank}.jsonl")
                      for kind in ("dispatch", "gdn")]
        ranks[rank] = {}
        for label in labels:
            arms = tuple(f"{arm}-{label}-trace" for arm in ("solo", "mixed"))
            enabled = label.startswith(("gdn", "combined"))
            counts = [sum(x["label"] == arm and x["boundary"] == "ie020-wmma-applied"
                          for x in gdn) for arm in arms]
            if counts != [int(enabled)] * 2:
                raise ValueError(f"unexpected rank {rank} dispatch for {label}")
            ranks[rank][label] = dict(dispatch=counts, gdn=compare(*(stages(gdn, a) for a in arms)),
                                       model=compare(*(stages(model, a) for a in arms)))
    return dict(logits={label: dict(solo_vs_mixed=controls(t["solo"], t["mixed"]),
                                     mixed_vs_stock_solo=controls(traces["stock"]["solo"], t["mixed"]))
                        for label, t in traces.items()},
                key=keys, repeat_exact=traces["combined0"] == traces["combined1"], ranks=ranks)


if __name__ == "__main__":
    run, prior, frozen = map(Path, sys.argv[1:])
    print(json.dumps(main(run, json.loads(prior.read_text()), json.loads(frozen.read_text())), indent=2))
