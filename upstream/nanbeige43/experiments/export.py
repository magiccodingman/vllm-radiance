"""Export completed timing waves without any prompts, service configuration or credentials."""

import json
import sys
from pathlib import Path

for path in sys.argv[1:]:
    root = Path(path)
    assert (root / "exit-status.txt").read_text().strip() == "0"
    for i, (name, kv, width, budget, tasks, opts) in enumerate(
        json.loads((root / "plan").read_text())
    ):
        assert name == "iq8r"
        if tasks == "score" or opts.get("profile-ops"):
            continue
        waves = [
            json.loads(line)
            for line in (root / f"a{i}" / "rows").read_text().splitlines()
        ]
        assert waves[0]["trial"] == -1
        expected = [
            (m, c, n, r) for m, c, n, reps in json.loads(tasks) for r in range(reps)
        ]
        for key, w in zip(expected, waves[1:], strict=True):
            assert key == tuple(w[k] for k in ("input", "c", "output", "trial"))
            assert len(w["rows"]) == w["c"] and all(x["cache"] == 0 for x in w["rows"])
            print(
                json.dumps(
                    dict(
                        run=root.name,
                        arm=i,
                        kv=kv,
                        width=width,
                        budget=budget,
                        options=opts,
                        **w,
                    ),
                    allow_nan=False,
                    separators=(",", ":"),
                )
            )
