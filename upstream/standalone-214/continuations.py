"""Score equal synthetic histories only up to their first differing token."""

import json
import math
import sys
from pathlib import Path


def waves(heldout=False):
    return [
        (length, [v + 8 for v in order] if heldout else order)
        for length in ([384, 2560] if heldout else [192, 2304])
        for order in [[0], [0], [0, 1, 2, 3], [3, 2, 1, 0], [0, 5, 6, 7]]
    ]


def wide_waves():
    return [(193, [0]), (193, list(range(32))), (2065, [0]), (2065, [3, 0, 1, 2])]


def fan_waves():
    return [
        (384, order)
        for order in ([0], list(range(8)), list(reversed(range(16))), list(range(32)))
    ]


def panel(rows, wide=False, fan=False):
    rows = list(rows)
    out = []
    heldout = bool(rows and rows[0]["order"] == [8])
    schedule = fan_waves() if fan else wide_waves() if wide else waves(heldout)
    for r, (length, order) in zip(rows, schedule, strict=True):
        if r["order"] != order:
            raise ValueError("invalid wave")
        for a, i in zip(r["results"], order, strict=True):
            expected = length + 17 * (i % 4) if fan else length
            if (a["i"], a["length"]) != (i, expected) or len(a["ids"]) != (
                24 if wide else 96
            ):
                raise ValueError("unexpected probe")
            for tok, top in zip(a["ids"], a["top"], strict=True):
                if len(top) != 5 or top[0][0] != tok:
                    raise ValueError(
                        "missing runner-up or token disagrees with greedy ranking"
                    )
            out.append(a)
    validate_scores(out)
    return out


def validate_scores(rows):
    for r in rows:
        for top in r["top"]:
            if (
                len({t for t, p in top}) != 5
                or not all(
                    type(t) is int and t >= 0 and math.isfinite(p) for t, p in top
                )
                or any(a[1] < b[1] for a, b in zip(top, top[1:]))
            ):
                raise ValueError("invalid top five")


def compare(pairs):
    forks = []
    count = 0
    identical = 0
    for x, y in pairs:
        if (x["length"], x["i"]) != (y["length"], y["i"]):
            raise ValueError("unmatched input")
        count += 1
        identical += x["top"] == y["top"]
        for k, (a, b) in enumerate(zip(x["ids"], y["ids"], strict=True)):
            if a != b:

                def margin(r):
                    p, q = r["top"][k][:2]
                    return round(p[1] - q[1], 6)

                forks.append(
                    dict(
                        pair=count - 1,
                        length=x["length"],
                        prompt=x["i"],
                        offset=k,
                        tokens=[a, b],
                        gaps=[margin(x), margin(y)],
                    )
                )
                break
    return dict(
        pairs=count,
        identical_ids=count - len(forks),
        identical_top5=identical,
        forks=forks,
    )


def within(p):
    return {
        label: compare((p[i + a], p[i + b]) for i in (0, 14) for a, b in idx)
        for label, idx in {
            "solo_repeat": [(0, 1)],
            "solo_mixed": [(0, 2), (0, 10)],
            "reverse": [(2, 9), (3, 8), (4, 7), (5, 6)],
            "other_peers": [(2, 10)],
        }.items()
    }


if __name__ == "__main__":
    a, b = [
        panel(map(json.loads, Path(name).read_text().splitlines()))
        for name in sys.argv[1:]
    ]
    print(
        json.dumps(
            dict(
                left=within(a), right=within(b), between=compare(zip(a, b, strict=True))
            ),
            indent=2,
        )
    )
