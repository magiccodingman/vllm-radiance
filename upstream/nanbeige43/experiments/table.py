"""Summarize complete waves from the bounded IQ8R tuning campaign."""

import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def summarize(path):
    groups = defaultdict(list)
    for line in path.read_text().splitlines():
        w = json.loads(line)
        groups[tuple(w[k] for k in ("run", "arm", "input", "c", "output"))].append(w)
    for key, waves in groups.items():

        def median(k):
            return round(statistics.median(w[k] for w in waves), 4)

        draft = sum(w["draft"] for w in waves)
        yield [
            *key,
            len(waves),
            median("wall_tps"),
            median("ttft"),
            median("median_decode"),
            round(median("wall_tps") / key[3], 3),
            round(sum(w["accepted"] for w in waves) / draft, 4) if draft else "",
            sum(w["acc_gated"] for w in waves) if "acc_gated" in waves[0] else "",
            sum(w["gated"] for w in waves) if "gated" in waves[0] else "",
        ]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        "run arm input clients output waves wall_tps ttft_s stream_tps client_share acceptance acc_gated gated".split()
    )
    writer.writerows(
        summarize(Path(__file__).resolve().parents[1] / "evidence/tuning.jsonl")
    )
