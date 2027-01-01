"""Transfer the block error objective using each tier's own starting matrices."""

import json
from pathlib import Path
from statistics import fmean

from compose import Rad, align

from pricing.allocate import best
from pricing.prices import BASE, BASE_SHA, HIGH, KV, LOW, OLD, WIDE, width
from repack import make

PINS = {
    "IQ3R": BASE_SHA,
    "IQ2R-L": "da5f1099fe796a7ea652bc35c221a5ef8b5922dbfe721056c9de0a6893bdc71f",
    "IQ2R": "134a844096ef47d7a9748fc70fe068398c538e5c11a267393d45d1bb2bf93d88",
    "IQ3R-L": "229fba81dccbf236ce530991210d1e664fa8e26bb9a55b0a875cd65ced74e4f9",
    "IQ3R-S": "f73d2441806dbf5d7abfe0ebb98b477ee85ead9df31b8d40acdf51438c9445c5",
    "IQ4R": "3dec0a57f191f680ca45178c8ca1a052fcc2efcb9b9d94126225188e3f2e4222",
}
TWO = LOW.replace("IQ3R-S", "IQ2R")


def choices(tier, base, pool):
    if tier not in PINS:
        raise ValueError(tier)
    result = {}
    for key, r in base.items.items():
        if not key.startswith("blk.") or r[14] < 4:
            continue
        bits = width(base, key)
        site = key.split(".")[2]
        if site == "attn_output":
            names = [WIDE]
        elif site in ("attn_k", "attn_v"):
            names = [WIDE if bits == 5 else KV]
        elif site in ("ffn_gate_up", "ffn_down", "attn_q", "attn_gate"):
            if tier.startswith("IQ2"):
                names = [LOW, BASE] if bits == 2 else [TWO]
            elif tier == "IQ4R":
                names = [HIGH] if bits == 5 else [KV, LOW, BASE]
            elif tier == "IQ3R-S":
                names = {2: [LOW, BASE], 3: [TWO, HIGH], 4: [LOW, BASE]}[bits]
            else:
                names = [HIGH] if bits == 3 else [LOW, BASE]
        else:
            raise ValueError(key)
        for name in names:
            src = pool[name]
            other = src.items[key]
            if other[4:15] != r[4:15]:
                raise ValueError((name, key))
            delta = width(src, key) - bits
            if not delta:
                continue
            if abs(delta) > 1 and site != "attn_output":
                continue
            if align(r[17]) == align(other[17]):
                raise ValueError(key)
            result[key] = name
            break
    return result


def donors():
    return {n: Rad(OLD / n) for n in (TWO, BASE, LOW, HIGH, KV, WIDE)}


def select(tier, policy="block"):
    if policy not in (
        "block",
        "protectq",
        "floor",
        "tail",
        "delayed",
        "joint",
        "relative",
        "guarded",
        "refined",
        "gradient",
        "robust",
        "microq",
        "microgate",
        "microother",
    ):
        raise ValueError(policy)
    from grids import digest

    path = OLD / f"{tier}-plus.rad"
    base = Rad(path)
    price_file = "layer" if tier == "IQ3R" else tier
    data = json.loads(Path(f"evaluation/{price_file}-prices.json").read_text())
    if digest(path) != data["base"] or data["base"] != PINS[tier]:
        raise ValueError("base")
    pool = donors()
    expected = choices(tier, base, pool)
    if expected != {k: v[0] for k, v in data["prices"].items()}:
        raise ValueError("coverage")
    if policy in ("delayed", "joint", "relative", "guarded"):
        data = json.loads(Path(f"evaluation/{tier}-propagation.json").read_text())
        if data["base"] != PINS[tier] or set(data["blocks"]) != set(
            map(str, range(52))
        ):
            raise ValueError("invalid propagation inputs")
    if policy == "refined":
        from pricing.refine import screen

        scores = screen(tier, data["base"], expected)
    if policy in ("gradient", "robust"):
        estimates = json.loads(Path(f"evaluation/{tier}-sensitivity.json").read_text())
        if (
            estimates["base"] != PINS[tier]
            or estimates["calibration"] != data["calibration"]
            or set(estimates["prices"]) != set(expected)
        ):
            raise ValueError("sensitivity provenance")
    items = []
    for key, (name, values) in data["prices"].items():
        if len(values) != 8:
            raise ValueError(key)
        before = width(base, key)
        after = width(pool[name], key)
        if policy == "protectq" and ".attn_q." in key and after < before:
            continue
        if (
            policy == "floor"
            and after < before
            and after < (4 if tier == "IQ4R" else 3)
        ):
            continue
        score = fmean(values)
        if policy == "tail":
            score = (score + fmean(sorted(values)[:2])) / 2
        if policy in ("delayed", "joint", "relative", "guarded"):
            index = int(key.split(".")[1])
            block = data["blocks"][str(index)][str(min(2, 51 - index))]
            score = fmean(block["solo"][key])
            if policy in ("relative", "guarded"):
                if policy == "guarded" and index < 6 and after < before:
                    continue
                score = fmean(
                    g / max(e, 1e-12)
                    for g, e in zip(block["solo"][key], block["control"], strict=True)
                )
            if policy == "joint" and key in block["keys"]:
                # Penalize observed interference without assuming joint bonuses survive.
                score += min(0, fmean(block["interaction"])) / len(block["keys"])
        if policy == "refined":
            if key not in scores:
                continue
            score = scores[key]
        if policy in ("gradient", "robust"):
            donor_name, gains, squares = estimates["prices"][key]
            if donor_name != name or len(gains) != 16 or len(squares) != 16:
                raise ValueError(key)
            from statistics import stdev

            score = fmean(gains)
            if policy == "robust":
                score -= stdev(gains) / 4
        items.append(
            (
                key,
                align(pool[name].items[key][17]) - align(base.items[key][17]),
                score,
            )
        )
    if policy.startswith("micro"):
        site = {"microq": "attn_q", "microgate": "attn_gate", "microother": "ffn_down"}[
            policy
        ]
        if tier == "IQ4R" and policy == "microother":
            site = "attn_gate"
        upgrades = (
            {site}
            if tier == "IQ2R"
            else ({"attn_output"} if policy == "microother" else {"attn_k", "attn_v"})
        )
        items = [
            item for item in items if item[1] > 0 and item[0].split(".")[2] in upgrades
        ] + sorted(
            [item for item in items if item[1] < 0 and item[0].split(".")[2] == site],
            key=lambda item: item[2],
            reverse=True,
        )[:2]
    gain, keys = best(items)
    if not keys or gain <= 0:
        print("retain original", tier, policy)
        return
    print(tier, len(keys), gain, flush=True)
    dest = Path(f"/models/{tier}-{policy}.rad")
    make(path, dest, {k: pool[expected[k]] for k in keys})
    if dest.stat().st_size != path.stat().st_size:
        raise ValueError("budget")
    prior = json.loads(path.with_suffix(".json").read_text())["weights"]
    out = json.loads(dest.with_suffix(".json").read_text())
    for k, (_, sha) in prior.items():
        if k not in keys and out["weights"][k][1] != sha:
            raise ValueError(k)
    print("verified budget and unchanged payloads", tier, flush=True)


if __name__ == "__main__":
    import sys

    select(*sys.argv[1:])
