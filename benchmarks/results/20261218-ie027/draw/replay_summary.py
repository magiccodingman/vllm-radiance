"""Check and export sanitized evidence from both IE027 BetterBench replay arms."""
import hashlib
import json
from pathlib import Path
from run_betterbench_receipted import summarize

root = Path.cwd()
out = {"session": root.name, "arms": {}, "cross": {}}
modes = ("solo", "paired", "late", "solo-repeat")
cases = (156, 172, 180, 204)


def changed(left, right):
    assert left["messages_sha256"] == right["messages_sha256"]
    assert left["prompt_tokens"] == right["prompt_tokens"]
    fields = ["content", "reasoning", "reasoning_content"]
    result = [k for k in fields if left["text_sha256"].get(k) != right["text_sha256"].get(k)]
    return result + [k for k in ("finish_reason", "completion_tokens") if left[k] != right[k]]


for lane in ("direct", "draft"):
    d = root / lane
    folder = d / "receipts"
    status = summarize(folder)
    assert status["status"] == "complete" and status["requests"] == {"ok": 24}
    arm = out["arms"][lane] = dict(samples=len((d / "counters.jsonl").read_text().splitlines()),
                                   manifest=hashlib.sha256((d / "inputs.sha256").read_bytes()).hexdigest(),
                                   cases={})
    rows = [json.loads(p.read_text())["record"] for p in sorted(folder.glob("request-*.json"))]
    for mode in modes:
        for i in cases:
            variants = arm["cases"].setdefault(i, {})
            target = rows.pop(0)
            assert target["prompt_id"] == ("json-transform-medium" if i == 172 else "prose-style-edit")
            assert target["text_sha256"].get("reasoning")
            variants[mode] = entry = {"target": target}
            entry["missing_answer"] = not bool(target["text_sha256"].get("content"))
            entry["vs_solo"] = changed(variants["solo"]["target"], target)
            if mode in ("paired", "late"):
                peer = entry["peer"] = rows.pop(0)
                delay = peer["offset_ns"] - target["offset_ns"]
                assert 0 <= delay < target["elapsed_ns"]
                entry["client_delay_ms"] = delay / 1e6
    assert not rows
for i in cases:
    out["cross"][i] = {}
    for mode in modes:
        a, b = [arm["cases"][i][mode] for arm in out["arms"].values()]
        out["cross"][i][mode] = {k: changed(a[k], b[k]) for k in ("target", "peer") if k in a}
out["passed"] = (
    all(not item["missing_answer"] and not item["vs_solo"]
        for arm in out["arms"].values() for case in arm["cases"].values() for item in case.values())
    and all(not changes for case in out["cross"].values()
            for mode in case.values() for changes in mode.values())
)
print(json.dumps(out, indent=2))
raise SystemExit(int(not out["passed"]))
