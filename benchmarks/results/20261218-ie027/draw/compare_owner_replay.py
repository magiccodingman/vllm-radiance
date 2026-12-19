"""Compare fresh paired December answers against the graded R113 records."""
import hashlib
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
prefix = Path(sys.argv[1])
quality = json.loads((root / "owner-quality.json").read_bytes())


def require(ok, context):
    if not ok:
        raise ValueError(context)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def archive(name):
    data = (root / name).read_bytes()
    require(digest(data) == quality["source_sha256"][name], name)
    return json.loads(data)


def rows(data):
    return [json.loads(line) for line in data.splitlines()]


def history(panel, mode):
    if panel == "depth":
        old = (prefix.parent / "ie027-fourdepth-QZAN3Sft/results.jsonl").read_bytes()
        require(digest(old) == archive("four-quality.json")["draft"]["receipt_sha256"], panel)
        return [dict(response_sha256=digest(r["response"].encode()), finish=r["finish"],
                     prompt_tokens=r["usage"]["prompt_tokens"], task=r["task"]) for r in rows(old)]
    if panel == "Razor":
        return archive("razor-summary.json")[mode]
    if panel == "EF":
        return [r[mode] for r in archive("ef-summary.json")["rows"]]
    return [r[mode] for r in archive("application.json")["cases"]]


def summarize(mode):
    summary = {}
    total = 0
    for panel, filename in {
        "depth": f"depth-{mode}/results.jsonl", "EF": f"ef/{mode}.jsonl",
        "Razor": f"razor/{mode}.jsonl", "application": f"app/{mode}/application-results.jsonl"
    }.items():
        data = Path(f"{prefix}-{filename}").read_bytes()
        fresh = rows(data)
        baseline = quality["panels"][panel]
        require(len(fresh) == baseline["count"], panel)
        for i, (r, old) in enumerate(zip(fresh, history(panel, mode), strict=True)):
            key = (mode, panel, i)
            require(digest(r["response"].encode()) == old["response_sha256"], key)
            require(r["finish"] == old["finish"], key)
            require(r["usage"]["prompt_tokens"] == old["prompt_tokens"], key)
            if panel == "depth":
                require(r["task"] == old["task"], key)
            if panel in ("depth", "EF"):
                require(r["passed"] is (i not in baseline["failed_indices"]), key)
        seconds = sum(r["seconds"] for r in fresh)
        total += seconds
        summary[panel] = dict(records_sha256=digest(data), matched=len(fresh),
                              seconds=seconds, tokens=sum(r["usage"]["completion_tokens"] for r in fresh),
                              passed=baseline[mode], grade="fresh" if panel in ("depth", "EF")
                              else "R113 identical answer")
    return dict(panels=summary, client_seconds=total, passed=sum(p["passed"] for p in summary.values()))


direct, draft = map(summarize, ("direct", "draft"))
print(json.dumps(dict(direct=direct, draft=draft,
                      speedup=direct["client_seconds"]/draft["client_seconds"]), indent=2))
