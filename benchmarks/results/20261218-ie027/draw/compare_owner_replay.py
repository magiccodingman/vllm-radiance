"""Compare fresh paired December answers against the graded R113 records."""
import hashlib
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
if len(sys.argv) not in (2, 3, 4, 5):
    raise SystemExit("usage: compare_owner_replay.py DIRECT_PREFIX [DRAFT_PREFIX [CHANGED_DRAFT_GRADES [CHANGED_DIRECT_GRADES]]]")
prefix = Path(sys.argv[1])
draft_prefix = Path(sys.argv[2]) if len(sys.argv) >= 3 else prefix
receipts = {mode: json.loads(Path(path).read_bytes())
            for mode, path in zip(("draft", "direct"), sys.argv[3:])}
paired = {}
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
    receipt = receipts.get(mode)
    paired[mode] = {}
    summary = {}
    total = 0
    for panel, filename in {
        "depth": f"depth-{mode}/results.jsonl", "EF": f"ef/{mode}.jsonl",
        "Razor": f"razor/{mode}.jsonl", "application": f"app/{mode}/application-results.jsonl"
    }.items():
        data = Path(f"{base}-{filename}").read_bytes()
        fresh = rows(data)
        paired[mode][panel] = [(digest(r["response"].encode()), r["finish"]) for r in fresh]
        baseline = quality["panels"][panel]
        require(len(fresh) == baseline["count"], panel)
        changes = {}
        if panel == "application" and receipt is not None:
            require(receipt["records_sha256"] == digest(data), "unbound grades")
            manifest = archive("application-preflight.json")
            require(receipt["image"] == manifest["image"], "grader image")
            changes = {v["index"]: v for v in receipt["changes"]}
            require(all(type(i) is int for i in changes), "grade index")
            require(len(changes) == len(receipt["changes"]), "duplicate grade")
        changed = []
        failed = set(baseline["failed_indices"])
        passed = baseline[mode]
        for i, (r, old) in enumerate(zip(fresh, history(panel, mode), strict=True)):
            key = (mode, panel, i)
            answer = digest(r["response"].encode())
            if answer != old["response_sha256"] and panel == "EF" and "direct" in receipts:
                # The pinned EF relay already graded this execution. Preserve
                # a changed response as a failed historical exact comparison.
                require(type(r["compile"]) is bool and type(r["passed"]) is bool, key)
                require(not r["passed"] or r["compile"], key)
                changed.append(i)
            elif answer != old["response_sha256"]:
                require(i in changes, key)
                result = changes.pop(i)
                require(result["response_sha256"] == answer and result["finish"] == r["finish"], key)
                require(result["contract_sha256"] == manifest["cases"][i]["contract_sha256"], key)
                grade = result["grade"]
                require(grade["exitCode"] not in (125, 126, 127), "grader infrastructure")
                require(grade["status"] in ("passed", "failed") and
                        grade["passed"] is (grade["status"] == "passed"), key)
                if grade["passed"]:
                    failed.discard(i)
                else:
                    failed.add(i)
                passed = len(fresh) - len(failed)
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
                                  passed=passed, grade="fresh" if panel == "EF" else "fresh changed, retained identical",
                                  exact_parity=False)
        if "direct" in receipts:
            summary[panel]["failed_indices"] = sorted(failed)
    return dict(panels=summary, client_seconds=total, passed=sum(p["passed"] for p in summary.values()))


direct, draft = map(summarize, ("direct", "draft"))
report = dict(direct=direct, draft=draft, speedup=direct["client_seconds"]/draft["client_seconds"])
if "direct" in receipts:
    report["historical_response_and_finish_exact"] = all(
        not p.get("changed_indices") for result in (direct, draft) for p in result["panels"].values())
    # Keep comparisons against the historical archive separate from fresh pair identity.
    report["paired_response_and_finish_differences"] = {
        panel: [i for i, (a, b) in enumerate(zip(items, paired["draft"][panel], strict=True)) if a != b]
        for panel, items in paired["direct"].items()
    }
print(json.dumps(report, indent=2))
