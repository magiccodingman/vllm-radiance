"""Exact aligned-byte exchange among already encoded projections."""

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev


def best(items):
    # Equal-cost candidates are interchangeable for the additive objective.
    # Take their ranked prefixes, including the empty prefix for each cost.
    buckets = defaultdict(list)
    for name, cost, score in items:
        if not math.isfinite(score) or not cost:
            raise ValueError(name)
        buckets[cost].append((score, name))
    prices = {0: (0.0, ())}
    for cost, group in sorted(buckets.items(), key=lambda x: abs(x[0]), reverse=True):
        seq = sorted(group, reverse=True)
        prefixes = [(0.0, ())]
        for value, key in seq:
            total, keys = prefixes[-1]
            prefixes.append((total + value, keys + (key,)))
        nxt = {}
        for delta, (value, keys) in prices.items():
            for i, (reward, picks) in enumerate(prefixes):
                index = delta + cost * i
                if value + reward > nxt.get(index, (-math.inf,))[0]:
                    nxt[index] = value + reward, keys + picks
        prices = nxt
    return prices[0]


def generate(data, base, resolve, align):
    rows = data["prices"]
    out = {}
    for label, weight, allowed in [
        ("static", 1.0, None),
        ("block", 0.0, None),
        ("stable", 1.0, None),
        ("strict", 2.0, None),
        ("attention", 1.0, "attn"),
        ("mlp", 1.0, "ffn"),
    ]:
        items = []
        for key, (name, values) in rows.items():
            if label == "static" and ".attn_output." in key:
                continue
            if allowed and not key.split(".")[2].startswith(allowed):
                continue
            if len(values) != 8:
                raise ValueError(key)
            delta = align(resolve(name).items[key][17]) - align(base.items[key][17])
            items.append(
                (
                    key,
                    delta,
                    fmean(values) - weight * stdev(values) / math.sqrt(len(values)),
                )
            )
        score, keys = best(items)
        out[label] = {k: rows[k][0] for k in keys}
        print(label, len(keys), score, flush=True)
    return out


if __name__ == "__main__":
    from pricing.prices import BASE, BASE_SHA, align, donor, validate

    data = json.loads(Path("evaluation/layer-prices.json").read_text())
    if data["base"] != BASE_SHA or len(data["prices"]) != 364:
        raise ValueError("incomplete price sheet")
    maps = generate(data, donor(BASE), donor, align)
    with Path("evaluation/exchanges.json").open("x") as f:
        json.dump(
            {k: validate(v) for k, v in maps.items()}, f, indent=2, sort_keys=True
        )
