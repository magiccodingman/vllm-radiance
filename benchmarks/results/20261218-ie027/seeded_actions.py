"""Paired diagnostic only. The original 30/30 unseeded gate remains separate."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from urllib.request import Request, urlopen


def run(out):
    gate = Path("benchmarks/bin/run_tool_schema_gate.sh").read_bytes()
    if hashlib.sha256(gate).hexdigest() != "3b50c0a520f4bb103e5135ef42951851886abcc81a8d4dc66c54444440f9652e":
        raise ValueError("review predicate change")
    predicate = gate.decode().split("--argjson attempt \"$attempt\" '", 2)[-1].split("' \"$response\"")[0]
    if "as $all_valid" not in predicate:
        raise ValueError("no original predicate")
    fixture = json.loads(Path("benchmarks/fixtures/tool-schema-multitool.json").read_text())
    fixture["model"] = "qwen4-amd-mxfp4-smoke"
    if fixture != json.loads(Path("request.json").read_text()) or "seed" in fixture:
        raise ValueError("baseline request changed")
    with out.open("x") as fp:
        for i, seed in enumerate([*range(30), 0, 1, 2]):
            req = Request("http://127.0.0.1:18746/v1/chat/completions",
                          data=json.dumps(dict(fixture, seed=seed)).encode(),
                          headers={"Content-Type": "application/json"})
            with urlopen(req, timeout=30) as response:
                raw = response.read()
            result = json.loads(subprocess.check_output(
                ["jq", "-c", "--argjson", "attempt", str(i+1), predicate], input=raw))
            message = json.loads(raw)["choices"][0]["message"]
            calls = [c["function"] for c in message.get("tool_calls") or []]
            print(json.dumps(dict(seed=seed, passed=result["pass"], name=result.get("name"),
                                  calls=len(calls), sha256=hashlib.sha256(
                                      json.dumps(calls, sort_keys=True).encode()).hexdigest())),
                  file=fp, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))


def summarize(root):
    report = {}
    rows = {}
    for lane in ("direct", "draft"):
        results = list(map(json.loads, (root/lane/"actions.jsonl").read_text().splitlines()))
        if [x["seed"] for x in results] != [*range(30), 0, 1, 2]:
            raise ValueError("incomplete or reordered seed panel")
        rows[lane] = results[:30]
        report[lane] = dict(passes=sum(x["passed"] for x in results[:30]),
                            misses=[x["seed"] for x in results[:30] if not x["passed"]],
                            exact_repeats=sum(a == b for a, b in zip(results[:3], results[30:], strict=True)))
    pairs = list(zip(rows["direct"], rows["draft"], strict=True))
    report["action_matches"] = sum(x["name"] == y["name"] for x, y in pairs)
    report["exact_call_matches"] = sum(x["sha256"] == y["sha256"] for x, y in pairs)
    return report
