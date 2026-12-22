"""Compare long solo greedy executions with the original timed stream digests."""

import json
import sys
from hashlib import sha256
from pathlib import Path
from statistics import median


def audit(root, original):
    baseline = {}
    for arm in original:
        m, _, w, b, mode, *opt = arm["plan"]
        if mode not in ("bench", "full"):
            continue
        for wave in arm["waves"]:
            if wave["c"] == 1 and wave["input"] == 512 and wave["trial"] >= 0:
                baseline[m, w, wave["trial"]] = wave["rows"][0]["digest"]
    for i, plan in enumerate(json.loads((root / "plan").read_text())):
        if plan[4] != "audit":
            continue
        m, _, w, b, mode, *opt = plan
        panel = json.loads((root / f"a{i}/audit.json").read_text())
        assert len(panel) == 3
        for r in panel:
            a, b = r["runs"]
            for x in (a, b):
                assert (
                    len(x["ids"]) == 128
                    and not x["cache"]
                    and bool(x["draft"]) == bool(w)
                )
                assert x["digest"] == sha256(json.dumps(x["ids"]).encode()).hexdigest()
            z = r.get("top", [])
            yield dict(
                model=m,
                depth=3 if opt else w,
                trial=r["trial"],
                repeat=a["ids"] == b["ids"],
                original=None if opt else a["digest"] == baseline[m, w, r["trial"]],
                exact=a["digest"] == baseline[m, 0, r["trial"]],
                position=r.get("position"),
                target=r.get("target"),
                drafted=r.get("drafted"),
                replay=[(e["id"], round(e["logprob"], 6)) for e in z],
                eos=next(
                    (i for i, tok in enumerate(a["ids"]) if tok in (166101, 166102)),
                    None,
                ),
                tps=round(median([128 / x["elapsed"] for x in (a, b)]), 3),
                digests=[a["digest"], b["digest"]],
            )


if __name__ == "__main__":
    with Path("evidence/runs.jsonl").open() as f:
        print(
            json.dumps(
                list(audit(Path(sys.argv[1]), list(map(json.loads, f)))), indent=2
            )
        )
