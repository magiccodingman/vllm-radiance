"""Export only public synthetic probes, timing metrics and resource summaries."""

import json
import re
import sys
from pathlib import Path


def extract(root):
    plan = json.loads((root / "plan").read_text())
    timing = {
        line.split()[1]: float(line.split()[0])
        for line in (root / "session-timing.tsv").read_text().splitlines()
    }
    stats = []
    for s in (
        (root / "resources.jsonl").read_text().splitlines()
        if (root / "resources.jsonl").exists()
        else []
    ):
        stats.append(json.loads(s))
    for i, arm in enumerate(plan):
        k = f"a{i}"
        d = root / k
        if k + "-ready" not in timing or not (d / "rows").is_file():
            continue
        waves = [json.loads(s) for s in (d / "rows").read_text().splitlines() if s]
        samples = [
            s
            for s in stats
            if timing[k + "-ready"]
            <= s["t"]
            <= timing.get(k + "-end", timing.get("restore_begin", 0))
        ]
        log = next(
            (
                p
                for p in [
                    d / "runtime.log",
                    *d.glob("*.tail"),
                    root / (root.name + "-" + k + ".log"),
                ]
                if p.exists() and p.stat().st_size
            ),
            None,
        )
        lines = log.read_text(errors="replace").splitlines() if log else []
        data = dict(
            run=root.name,
            lane=k,
            plan=arm,
            completed=k + "-end" in timing,
            config=(d / "config.yaml").read_text(),
            waves=waves,
            peak_gib=round(
                max(s["cards"][0]["mem_info_vram_used"] for s in samples) / 2**30, 3
            )
            if samples
            else None,
            log=[
                l.strip()[:300]
                for l in lines
                if re.search(
                    r"vram split |kv cache +[0-9.]+ GiB a card:|draft policy:|short block|nbscale|ready.*card|loaded on card|weights are block",
                    l,
                    re.I,
                )
            ],
        )
        for f in ["chat", "check", "diff", "top", "forced"]:
            if (d / (f + ".json")).exists():
                data[f] = json.loads((d / (f + ".json")).read_text())
        yield data


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        for row in extract(Path(arg)):
            print(json.dumps(row, allow_nan=False, separators=(",", ":")))
