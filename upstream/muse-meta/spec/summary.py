"""Summarize complete 192-token agent panels. Keep profiles visibly separate."""

import json
import sys
from pathlib import Path


def summarize(lanes):
    for lane in lanes:
        cases = lane.get("mix", [])
        if len(cases) != 6:
            continue
        if [x["case"] for x in cases] != list(range(6)):
            raise ValueError("unexpected case order")
        opts = lane["plan"][-1]
        serial = cases[:5]
        proposed = sum(c["stats"]["radiance:draft_tokens_total"] for c in serial)
        accepted = sum(c["stats"]["radiance:draft_accepted_total"] for c in serial)
        print(
            lane["run"],
            lane["lane"],
            "sampled" if cases[0].get("sampled") else "greedy",
            round(960 / sum(c["elapsed"] for c in serial), 1),
            round(cases[-1]["tps"]),
            f"{accepted / proposed:.1%}" if proposed else "n/a",
            max(lane["peak_GiB"]),
            opts,
        )


if __name__ == "__main__":
    print("Run lane mode serial_TPS C5_TPS accepted peak_GiB settings")
    summarize(json.loads(Path(sys.argv[1]).read_text()))
