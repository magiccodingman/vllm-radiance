"""Summarize rejected proposal controls, retaining any wire fidelity failures."""
import json
from pathlib import Path
import sys

from assess_flip import select


def changes(a, b):
    keys = set(a) | set(b)
    return sorted(k for k in keys if a.get(k) != b.get(k))


def first(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                None if len(a) == len(b) else min(len(a), len(b)))


def read(path):
    return json.loads(path.read_text())


def validate_exchange(p, rank, mode, trial):
    old, new = (1220, 1902) if mode == "peeronly" else (1902, 1220)
    if (p["rank"] != rank or p["mode"] != mode or p["after"][-1] != trial[1:]
            or p["before"][:-1] != p["after"][:-1]
            or p["before"][-1] != [3274, old, 460] or trial[2] != new):
        raise ValueError("incorrect suffix exchange")


def summarize(root):
    report = dict(run=root.name)
    for mode in ("peeronly", "second"):
        before, on, after = [read(root / "parameter" / phase / (mode+".json"))
                             for phase in ("before", "on", "after")]
        if not before.keys() == on.keys() == after.keys():
            raise ValueError("owner mismatch")
        a, b = before["peer"], on["peer"]
        if (a["prompt_token_ids"] != b["prompt_token_ids"] or
                a["token_ids"][:16] != b["token_ids"][:16] or b["token_ids"][2] != 27867):
            raise ValueError("committed prefix changed")
        history = [b["prompt_token_ids"][-1], *b["token_ids"][:16]]
        result = dict(on_changes={k: changes(before[k], on[k]) for k in before},
                      after_changes={k: changes(before[k], after[k]) for k in before},
                      first_token_change=first(a["token_ids"], b["token_ids"]),
                      first_score_change=first(a["logprobs"]["top_logprobs"],
                                               b["logprobs"]["top_logprobs"]),
                      index16=[a["token_ids"][16], b["token_ids"][16]], ranks=[])
        for rank in range(2):
            trace = root / "trace"
            rows = [r for r in map(json.loads, (trace/f"rank{rank}.jsonl").read_text().splitlines())
                    if r["mode"] == mode]
            committed = select(rows, mode, rank, history, all_rows=True)
            trial = [r["consumed"] for r in rows if r["call"] == 2]
            if (len(trial) != 4 or trial[:2] != [760, 3274] or trial[3] != 460
                    or committed[3]["call"] != 3 or committed[3]["consumed"] != 27867):
                raise ValueError("unexpected rejection")
            if (trace/"exchange").exists():
                p = read(trace/f"proposal-{mode}-{rank}.json")
                validate_exchange(p, rank, mode, trial)
            result["ranks"].append(dict(discarded=trial[2], scores=committed[-1]["scores"],
                                         taps=[r["taps"] for r in committed]))
        report[mode] = result
    return report


def compare(roots):
    reports = [summarize(r) for r in roots]
    for report in reports:
        for mode in ("peeronly", "second"):
            for rank, row in enumerate(report[mode]["ranks"]):
                for label, other in (("same_mode", mode),
                                     ("opposite", "second" if mode == "peeronly" else "peeronly")):
                    base = reports[0][other]["ranks"][rank]["taps"]
                    row[label] = [first(x, y) for x, y in zip(zip(*base, strict=True),
                                                               zip(*row["taps"], strict=True), strict=True)]
    for report in reports:
        for mode in ("peeronly", "second"):
            for row in report[mode]["ranks"]:
                del row["taps"]
    return reports


if __name__ == "__main__":
    print(json.dumps(compare(list(map(Path, sys.argv[1:]))), indent=2))
