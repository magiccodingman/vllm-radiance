"""Compare synthetic JSONL probes. A pass does not certify free generation."""

import json
from pathlib import Path
import sys


def require(ok, message):
    if not ok:
        raise ValueError(message)


def adapters(rows):
    by_name = {}
    loads = []
    mixed = 0
    for row in rows:
        name = row.get("name")
        if "load" in row:
            if row["load"]:
                loads.append(round(row["ms"], 3))
        elif "scores" in row:
            require(len(row["scores"]) == 3, "expected three prompts")
            by_name.setdefault(name, []).append(row["scores"])
        else:
            require(set(row["order"]) == set(by_name), "incomplete mixed roster")
            for alias, value in zip(row["order"], row["mixed"], strict=True):
                require(value == by_name[alias][0][0], "mixed score mismatch")
                mixed += 1
    require(len(by_name) > 1 and "" in by_name, "missing control")
    for name, runs in by_name.items():
        require(len(runs) == 2 and runs[0] == runs[1], "reload drift")
        if name:
            require(runs[0] != by_name[""][0], "no measurable adapter effect")
    require(mixed == 4 * len(by_name), "mixed passes missing")
    return dict(identities=len(by_name), mixed_exact=mixed, load_ms=loads)


def fixed(before, after):
    pairs = 0
    deltas = []
    winners = 0
    seen = [{}, {}]
    for a, b in zip(before, after, strict=True):
        require(
            (a["length"], a["order"]) == (b["length"], b["order"]), "geometry differs"
        )
        for x, y in zip(a["probes"], b["probes"], strict=True):
            key = x["input"]
            require(key == y["input"], "history differs")
            pairs += 1
            winners += x["ids"] == y["ids"]
            for m, item in zip(seen, (x, y)):
                m.setdefault(key, []).append(item)
            if x["scores"][0]["id"] == y["scores"][0]["id"]:
                deltas.append(
                    abs(x["scores"][0]["logprob"] - y["scores"][0]["logprob"])
                )
    require(pairs == 28 and len(seen[0]) == 14, "incomplete histories")

    def drift(m, k):
        return sum(any(v[k] != vs[0][k] for v in vs) for vs in m.values())

    return dict(
        pairs=pairs,
        same_token=winners,
        repeated_histories=sum(len(v) > 1 for v in seen[0].values()),
        histories_with_id_drift=[drift(m, "ids") for m in seen],
        histories_with_top5_drift=[drift(m, "scores") for m in seen],
        identical_top5=sum(
            a["scores"] == b["scores"]
            for k in seen[0]
            for a, b in zip(seen[0][k], seen[1][k])
        ),
        max_common_winner_logprob_shift=max(deltas, default=None),
    )


if __name__ == "__main__":

    def read(p):
        return list(map(json.loads, Path(p).read_text().splitlines()))

    a, b, *slots = sys.argv[1:]
    print(
        json.dumps(
            dict(
                fixed=fixed(read(a), read(b)), slots=[adapters(read(p)) for p in slots]
            ),
            indent=2,
        )
    )
