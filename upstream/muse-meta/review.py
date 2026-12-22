"""Audit the retained observations without starting a server."""

import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

from recipe import build

root = Path(__file__).resolve().parent
tokenizer = Tokenizer.from_file(sys.argv[1])
cases = json.loads((root / "sanity.json").read_text())
out = root.parents[1] / "benchmarks/results/20261221-muse-meta"
data = json.loads((out / "receipts.json").read_text())
efficient = out.parent / "20261222-muse-efficient" / "receipts.json"
data.extend(json.loads(efficient.read_text()))
for d in data:
    run = d["run"][-8:]
    assert d["lane_finished"] and d["restored"]
    if d["run"].startswith("muse-eff-"):
        assert d["session_exit"] == 0
        assert d["replicas"] in (1, 2)
        assert len(set(d["plugins"])) == 2
        assert "num-speculative-tokens:" in d["config"]
        for row in d["rows"]:
            if row.get("drafted"):
                assert 0 <= row["accepted"] <= row["drafted"]
    elif "standalone" not in d:
        assert build(run, d["lane"])["experimental"]
    for row in d["rows"]:
        assert abs(row["tps"] * row["elapsed"] - row["size"] * row["count"]) < 1e-5
        if "rows" in row:
            assert len(row["rows"]) == row["size"]
            assert all(r["tokens"] == row["count"] for r in row["rows"])
    if "sanity_ids" in d:
        ids = d["sanity_ids"]
        assert len(ids) == len(cases)
        got = [
            tokenizer.decode(t, skip_special_tokens=False).split("<|")[0].strip()
            for t in ids
        ]
        print(run, d["lane"], sum(r == q["expected"] for r, q in zip(got, cases)), got)
print(len(data), "lanes checked")
