"""A02 matched sampled action and schema report. No raw content exported."""
import json
import sys
import subprocess
from pathlib import Path
from hashlib import sha256

from summarize_acceptance import replay_digest


def read(root):
    path = root / "parameter/tool"
    rows = list(map(json.loads, (path / "results.jsonl").read_text().splitlines()))
    summary = json.loads((path / "summary.json").read_text())
    assert [r["attempt"] for r in rows] == list(range(1, 31))
    assert sum(r["pass"] for r in rows) == summary["passes"]
    # Re-evaluate the original argument predicate separately from action choice.
    gate = (root / "benchmarks/bin/run_tool_schema_gate.sh").read_bytes()
    if sha256(gate).hexdigest() != "3b50c0a520f4bb103e5135ef42951851886abcc81a8d4dc66c54444440f9652e":
        raise ValueError("gate changed")
    source = gate.decode()
    pred = source[source.index(".choices[0].message.tool_calls"):source.index(" as $all_valid")]
    files = [path / "raw" / f"{i:03}.json" for i in range(1, 31)]
    valid = subprocess.check_output(["jq", "-c", pred, *files], text=True).splitlines()
    if len(valid) != 30:
        raise ValueError("incomplete gate")
    return dict(argument_checks_passed=valid.count("true"), run=root.name, summary=summary,
                request=sha256((path / "request.json").read_bytes()).hexdigest(),
                sequence=replay_digest(path),
                misses=[{k:v for k,v in r.items() if k != "arguments"}
                        for r in rows if not r["pass"]])


if __name__ == "__main__":
    direct, draft = map(Path, sys.argv[1:])
    assert (direct / "parameter/candidate.env").read_bytes() == (draft / "parameter/candidate.env").read_bytes()
    a, b = read(direct), read(draft)
    assert a["request"] == b["request"]
    print(json.dumps(dict(target=a, speculative=b), indent=2))
