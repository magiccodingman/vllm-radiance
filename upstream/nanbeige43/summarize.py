"""Derive one summary row per matched prompt length, load and runtime policy."""

import csv
import json
import sys
from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import median


def summary(runs):
    groups = defaultdict(list)
    for r in runs:
        fmt, kv, width, batch, phase, *short = r["plan"]
        if phase in ("screen", "check"):
            continue
        for w in r["waves"]:
            if w["trial"] < 0:
                continue
            key = (fmt, kv, width, batch, short[0] if short else 0, w["input"], w["c"])
            if len(w["rows"]) != w["c"] or any(x["cache"] for x in w["rows"]):
                raise ValueError("cached or incomplete wave")
            if (
                not isclose(w["seconds"] * w["wall_tps"], w["c"] * w["output"])
                or w["output"] != 128
            ):
                raise ValueError("token accounting")
            if not 0 <= w["accepted"] <= w["draft"] or bool(width) != bool(w["draft"]):
                raise ValueError("draft accounting")
            if not all(
                isfinite(w[k]) and w[k] > 0
                for k in ("median_decode", "ttft", "wall_tps")
            ):
                raise ValueError("invalid timing")
            groups[key].append(w)
    for (fmt, kv, width, batch, short, length, c), ws in sorted(groups.items()):
        if sorted(w["trial"] for w in ws) != [0, 1, 2]:
            raise ValueError("missing or duplicate trial")

        def med(k):
            return median(w[k] for w in ws)

        def val(v):
            return round(v, 3)

        yield dict(
            model=fmt,
            kv=kv,
            width=width,
            prefill=batch,
            short_from=short,
            input=length,
            c=c,
            output=128,
            total_tps=val(med("wall_tps")),
            per_request_share=val(med("wall_tps") / c),
            decode_tps=val(med("median_decode")),
            ttft_ms=val(med("ttft") * 1000),
            wave_s=val(med("seconds")),
            accept_pct=val(
                100 * sum(w["accepted"] for w in ws) / sum(w["draft"] for w in ws)
            )
            if width
            else "",
            low_tps=val(min(w["wall_tps"] for w in ws)),
            high_tps=val(max(w["wall_tps"] for w in ws)),
        )


if __name__ == "__main__":
    with Path(sys.argv[1]).open() as f:
        rows = list(summary(map(json.loads, f)))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
