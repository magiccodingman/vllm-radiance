import hashlib
import json
import sys
from pathlib import Path


schedule = [
    (1, 206, 1),
    (1, 171, 64),
    (1, 171, 128),
    (4, 171, 128),
    (8, 171, 128),
    (16, 171, 128),
    (4, 2048, 64),
    (4, 171, 128, True),
    (1, 171, 128),
]


def distances(a, b):
    assert len(a) == len(b)
    return [
        next((i for i, (x, y) in enumerate(zip(xs, ys, strict=True)) if x != y), None)
        for xs, ys in zip(a, b, strict=True)
    ]


def load(p):
    rows = [json.loads(s) for s in (p / "result/waves.jsonl").read_text().splitlines()]
    for r, spec in zip(rows, schedule, strict=True):
        if (r["size"], r["context"], r["count"], r["reverse"]) != (
            *spec[:3],
            len(spec) == 4,
        ):
            raise ValueError("unmatched wave schedule")
        d = r["counters"]
        if not 0 <= d["draft_accepted"] <= d["draft_tokens"] or r["elapsed"] <= 0:
            raise ValueError("invalid timing or counters")
    assert all(
        len(r["ids"]) == r["size"] and all(len(t) == r["count"] for t in r["ids"])
        for r in rows
    )
    return rows


def summary(p, ref):
    rows = load(p)
    result = dict(
        file_sha=hashlib.sha256((p / "result/waves.jsonl").read_bytes()).hexdigest()
    )
    result["repeat"] = distances(rows[2]["ids"], rows[8]["ids"])
    result["reverse"] = distances(rows[3]["ids"], rows[7]["ids"])
    result["focal"] = distances(rows[2]["ids"] * 3, [r["ids"][0] for r in rows[3:6]])
    result["waves"] = []
    for i, r in enumerate(rows):
        d = r["counters"]
        v = {k: val for k, val in r.items() if k != "ids"}
        v["acceptance"] = (
            d["draft_accepted"] / d["draft_tokens"] if d["draft_tokens"] else None
        )
        v["output_sha"] = hashlib.sha256(json.dumps(r["ids"]).encode()).hexdigest()
        if ref:
            t = ref[i]
            assert (t["size"], t["context"], t["count"]) == (
                r["size"],
                r["context"],
                r["count"],
            )
            v["first_difference"] = distances(t["ids"], r["ids"])
        result["waves"].append(v)
    peak = list(
        zip(
            *[
                list(map(int, line.split()))
                for line in (p / "vram").read_text().splitlines()
            ]
        )
    )
    result["peak"] = [round(max(c) / 2**30, 3) for c in peak]
    return result


if __name__ == "__main__":
    dirs = {}
    for arg in sys.argv[1:]:
        for p in Path(arg).glob("matched-*"):
            if p.name in dirs or not (p / "server.log").is_file():
                raise ValueError(f"duplicate or incomplete arm {p}")
            dirs[p.name] = p
    if not dirs:
        raise ValueError("no matched arms")
    data = {}
    for name, p in sorted(dirs.items()):
        refname = name.replace("efficient-df", "efficient").rsplit("-", 2)[0] + (
            "-0-bf16" if name.endswith(("bf16", "adapt")) else "-0-kv"
        )
        ref = load(dirs[refname]) if refname in dirs and refname != name else None
        if refname != name and ref is None:
            raise ValueError(f"missing target {refname}")
        d = data[name] = summary(p, ref)
        rows = d["waves"][2:7]
        print(
            name,
            *[round(r["tps"], 1) for r in rows],
            d["reverse"],
            d["repeat"],
            d["focal"],
            d["peak"],
            sum(i is None for r in rows for i in r.get("first_difference", [])),
        )
    Path("receipts/matched.json").write_text(json.dumps(data, indent=2))
