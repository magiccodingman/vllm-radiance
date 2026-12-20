"""Compare fresh paired December answers against the graded R113 records."""
import hashlib
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
if len(sys.argv) not in (2, 3, 4):
    raise SystemExit("usage: compare_owner_replay.py DIRECT_PREFIX [DRAFT_PREFIX [CHANGED_DRAFT_GRADES]]")
prefix = Path(sys.argv[1])
draft_prefix = Path(sys.argv[2]) if len(sys.argv) >= 3 else prefix
receipt = json.loads(Path(sys.argv[3]).read_bytes()) if len(sys.argv) == 4 else None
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
    base = draft_prefix if mode == "draft" else prefix
    summary = {}
    total = 0
    for panel, filename in {
        "depth": f"depth-{mode}/results.jsonl", "EF": f"ef/{mode}.jsonl",
        "Razor": f"razor/{mode}.jsonl", "application": f"app/{mode}/application-results.jsonl"
    }.items():
        data = Path(f"{base}-{filename}").read_bytes()
        fresh = rows(data)
        baseline = quality["panels"][panel]
        require(len(fresh) == baseline["count"], panel)
        changes = {}
        if panel == "application" and mode == "draft" and receipt is not None:
            require(receipt["records_sha256"] == digest(data), "unbound grades")
            manifest = archive("application-preflight.json")
            require(receipt["image"] == manifest["image"], "grader image")
            changes = {v["index"]: v for v in receipt["changes"]}
            require(len(changes) == len(receipt["changes"]), "duplicate grade")
        changed = []
        passed = baseline[mode]
        for i, (r, old) in enumerate(zip(fresh, history(panel, mode), strict=True)):
            key = (mode, panel, i)
            answer = digest(r["response"].encode())
            if answer != old["response_sha256"]:
                require(i in changes, key)
                result = changes.pop(i)
                require(result["response_sha256"] == answer and result["finish"] == r["finish"], key)
                require(result["contract_sha256"] == manifest["cases"][i]["contract_sha256"], key)
                grade = result["grade"]
                require(grade["status"] in ("passed", "failed") and
                        grade["passed"] is (grade["status"] == "passed"), key)
                passed += int(grade["passed"]) - int(i not in baseline["failed_indices"])
                changed.append(i)
            require(r["finish"] == old["finish"], key)
            require(r["usage"]["prompt_tokens"] == old["prompt_tokens"], key)
            if panel == "depth":
                require(r["task"] == old["task"], key)
            if panel in ("depth", "EF"):
                require(r["passed"] is (i not in baseline["failed_indices"]), key)
        require(not changes, "extra grades")
        seconds = sum(r["seconds"] for r in fresh)
        total += seconds
        summary[panel] = dict(records_sha256=digest(data), matched=len(fresh),
                              seconds=seconds, tokens=sum(r["usage"]["completion_tokens"] for r in fresh),
                              passed=baseline[mode], grade="fresh" if panel in ("depth", "EF")
                              else "R113 identical answer")
        if changed:
            summary[panel].update(matched=len(fresh)-len(changed), changed_indices=changed,
                                  passed=passed, grade="fresh changed, retained identical",
                                  exact_parity=False)
    return dict(panels=summary, client_seconds=total, passed=sum(p["passed"] for p in summary.values()))


direct, draft = map(summarize, ("direct", "draft"))
print(json.dumps(dict(direct=direct, draft=draft,
                      speedup=direct["client_seconds"]/draft["client_seconds"]), indent=2))
