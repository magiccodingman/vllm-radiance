"""Join the approved December panels without changing individual grader verdicts."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sources = {}


def read(name):
    data = (ROOT / name).read_bytes()
    sources[name] = hashlib.sha256(data).hexdigest()
    if name.endswith(".jsonl"):
        return list(map(json.loads, data.splitlines()))
    return json.loads(data)


def check(condition):
    if not condition:
        raise ValueError("Incomplete or inconsistent quality evidence")


def main():
    panels = {}

    def record(name, pairs, count):
        check(len(pairs) == count)
        check(all(equal is True and type(a) is bool and type(b) is bool for equal, a, b in pairs))
        check(all(a == b for _, a, b in pairs))
        panels[name] = dict(count=count, direct=sum(a for _, a, b in pairs),
                            draft=sum(b for _, a, b in pairs),
                            failed_indices=[i for i, (_, a, b) in enumerate(pairs) if not a])

    depth = read("four-quality.json")["cases"]
    check(all(r["index"] == i and r[k] in ("passed", "failed")
              for i, r in enumerate(depth) for k in ("direct", "draft")))
    record("depth", [(r["answer_equal"], r["direct"] == "passed", r["draft"] == "passed")
                     for r in depth], 16)
    app = read("application.json")["cases"]
    contracts = read("application-preflight.json")
    grades = read("application-grades.jsonl")
    check(sources["application-grades.jsonl"] ==
          "840326b23d2806235f0df5b850d85733b6bad5b94202488f22c270d511785995")
    pairs = []
    for i, (r, g, c) in enumerate(zip(app, grades, contracts["cases"], strict=True)):
        check(i == r["index"] == g["index"] == c["index"])
        check(g["contract_sha256"] == c["contract_sha256"])
        check(g["status"] in ("passed", "failed") and g["passed"] == (g["status"] == "passed"))
        check(r["direct"]["response_sha256"] == r["draft"]["response_sha256"] and r["same_finish"])
        pairs.append((r["same_response"], g["passed"], g["passed"]))
    record("application", pairs, 20)
    ef = read("ef-summary.json")["rows"]
    record("EF", [(r["same_response"], r["direct"]["passed"], r["draft"]["passed"])
                  for r in ef], 3)
    razor = read("razor-summary.json")
    record("Razor", [(a["response_sha256"] == b["response_sha256"], a["passed"], b["passed"])
                     for a, b in zip(razor["direct"], razor["draft"], strict=True)], 3)
    print(json.dumps(dict(panels=panels, paired_final_answers=42,
                          direct=sum(p["direct"] for p in panels.values()),
                          draft=sum(p["draft"] for p in panels.values()),
                          application_image=contracts["image"], observed_sdk="10.0.301",
                          source_sha256=sources), indent=2))


if __name__ == "__main__":
    main()
