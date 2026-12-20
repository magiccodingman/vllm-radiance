"""Eager stage landmarks with explicit ownership and negative controls."""
import json
import sys
from pathlib import Path

from assess_flip import select

SITES = ["entry", "input", "attention", "mixed", "experts"]


def rows(path):
    return list(map(json.loads, path.read_text().splitlines()))


def read(root, baseline, mode, rank):
    before, on, after = (json.loads((root/"parameter"/p/(mode+".json")).read_text())
                         for p in ("before", "on", "after"))
    prior = json.loads((baseline/"parameter"/mode/"0.json").read_text())
    if not before == on == after:
        raise ValueError("within-run probe drift")
    if not before["peer"] == on["peer"] == after["peer"] == prior["peer"]:
        raise ValueError("peer wire drift")
    if any(msg[role][key] != prior[role][key] for msg in (before, on, after)
           for role in prior for key in ("prompt_token_ids", "token_ids", "finish_reason", "text")):
        raise ValueError("response drift")
    trace = root/"trace"
    history = [on["peer"]["prompt_token_ids"][-1], *on["peer"]["token_ids"][:16]]
    records = [v for v in rows(trace/f"rank{rank}.jsonl") if v["mode"] == mode]
    committed = select(records, mode, rank, history, all_rows=True)
    for index in (3, 4):
        v = committed[index]
        n = 4 if mode == "peeronly" else 8
        if (v["call"], v["rows"], v["row"], v["position"]) != (3, n, n-4+index-3, 10+index):
            raise ValueError("wrong landmark")
    result = rows(trace/f"early-{mode}-{rank}.jsonl")
    keys = [(x,y) for x,y,_ in result]
    layers = (4,5,6) if root.name.startswith("ie027-gap-") else (0,3,7,15)
    if len(keys) != len(set(keys)) or [k for k in keys if k[1] in SITES] != [(i,s) for i in layers for s in SITES]:
        raise ValueError("incomplete landmarks")
    return result, [msg == prior for msg in (before, on, after)], history


def assess(root, baseline):
    report = dict(run=root.name, ranks=[])
    for rank in (0, 1):
        a, solo, ha = read(root, baseline, "peeronly", rank)
        b, paired, hb = read(root, baseline, "second", rank)
        if ha != hb:
            raise ValueError("prefix mismatch")
        diff = []
        if [x[:2] for x in a] != [x[:2] for x in b]:
            raise ValueError("unmatched operation")
        for (i, site, left), (_, _, right) in zip(a, b, strict=True):
            for j, (x, y) in enumerate(zip(left, right, strict=True)):
                if x == y:
                    continue
                if not x or not y:
                    raise ValueError("missing state")
                diff.append([i, site, j, [p for p in range(2) if x[p] != y[p]]])
        report["ranks"].append(dict(rank=rank, solo_exact=solo, paired_exact=paired, sites=[v[:2] for v in a], diff=diff))
    return report


if __name__ == "__main__":
    print(json.dumps(assess(*map(Path, sys.argv[1:])), indent=2))
