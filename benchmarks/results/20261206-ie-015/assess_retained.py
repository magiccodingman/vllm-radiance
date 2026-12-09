"""Screen the retained TP2 BF16 operator receipt against the frozen contract."""

import json
from pathlib import Path
import sys

from qwen_r9700_lab.invariance_screen import Case, assess_geometry


path = Path(sys.argv[1])
source = json.loads(path.read_text())
cases = tuple(Case(*geometry) for geometry in ((1, 0), (2, 0), (8, 0), (1418, 1), (2834, 1417), (2834, 0)))
assert {rank["rank"] for rank in source["ranks"]} == {0, 1} and len(source["ranks"]) == 2
report = []
for rank in source["ranks"]:
    assert {name: role["shape"] for name, role in rank["roles"].items()} == {
        "qkv": [4608, 2048], "output": [2048, 2048],
    }
    for name, role in rank["roles"].items():
        report.append({
            "rank": rank["rank"], "operator": name, "weight_shape": role["shape"],
            **assess_geometry(cases, role["comparisons"], rel_l2_limit=0.005),
        })
print(json.dumps(report, indent=2))
