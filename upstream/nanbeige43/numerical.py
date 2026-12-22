"""Report greedy agreement and preserve every divergence, including after the first token."""

import json
from math import isfinite
from pathlib import Path


def same(a, b):
    return sum(x == y for x, y in zip(a, b, strict=True))


def report(rows, ref):
    controls = {}
    for r in rows:
        if "check" not in r:
            continue
        fmt, kv, w, batch, mode, *short = r["plan"]
        if not w and batch == 2048:
            controls[fmt] = r["check"]
    for r in rows:
        if "check" not in r:
            continue
        fmt, kv, w, batch, mode, *short = r["plan"]
        c = r["check"]
        solo = c["solo"]
        assert len(solo) == len(r["top"]) == 8
        scores = [x["logprobs"]["content"][0] for x in r["top"]]
        assert all(
            isfinite(item["logprob"]) for t in scores for item in t["top_logprobs"]
        )
        first = [a[0] for a in solo]
        baseline = controls[fmt]
        print(
            fmt,
            w,
            mode,
            "repeat,group,reverse_vs_group,solo_vs_target,group_vs_target,first_vs_cpu,first_vs_scores",
            same(solo, c["repeat"]),
            same(solo, c["batch"]),
            same(c["batch"], c["reverse"]),
            same(solo, baseline["solo"]),
            same(c["batch"], baseline["batch"]),
            same(first, [a[0] for a in ref["ids"]]),
            same(first, [a["id"] for a in scores]),
        )
        for k, v in r["diff"]["replay"].items():
            z = v["logprobs"]["content"][0]["top_logprobs"]
            print(
                "  solo replay", k, [(a["id"], round(a["logprob"], 4)) for a in z[:2]]
            )
        for k, vs in r.get("forced", {}).items():
            print(
                "  fixed prefix",
                k,
                [(v[0]["id"], round(v[0]["logprob"] - v[1]["logprob"], 4)) for v in vs],
            )


if __name__ == "__main__":
    d = Path(__file__).resolve().parent / "evidence"
    with (d / "runs.jsonl").open() as f:
        report(list(map(json.loads, f)), json.loads((d / "reference.json").read_text()))


def stream_agreement(runs):
    """Match only identical inputs, excluding warmups and the earlier screen."""
    base = {}

    def outputs(r):
        for w in r["waves"]:
            if w["trial"] >= 0 and w["output"] == 128:
                for i, t in enumerate(w["rows"]):
                    yield (r["plan"][0], w["input"], w["c"], w["trial"], i), t["digest"]

    for r in runs:
        _, _, width, batch, mode, *_ = r["plan"]
        if not width and batch == 2048 and mode != "screen":
            base.update(outputs(r))
    for r in runs:
        fmt, _, width, batch, mode, *_ = r["plan"]
        if mode == "screen" or (not width and batch == 2048):
            continue
        solo = []
        multi = []
        for key, digest in outputs(r):
            (solo if key[2] == 1 else multi).append(digest == base[key])
        print(
            fmt,
            mode,
            "exact 128-token outputs vs 2048 target",
            f"C1 {sum(solo)}/{len(solo)} grouped {sum(multi)}/{len(multi)}",
        )


if __name__ == "__main__":
    with (d / "runs.jsonl").open() as f:
        stream_agreement(list(map(json.loads, f)))
