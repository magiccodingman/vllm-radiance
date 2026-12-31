"""Recover frozen Muse donor recipes or compose a verified text-only comparison artifact."""

import argparse
import hashlib
import json
from pathlib import Path

from compose import Rad, compose
from grids import digest

ROOT = Path(__file__).parent / "evidence" / "comparison"


def load(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def recipes():
    data = load("recipes")
    names = data.pop("order")
    donors = load("donors")
    if set(donors) != set(data) or len(names) != 364 or len(set(names)) != 364:
        raise ValueError("bad recipe set")
    for tag, groups in data.items():
        rules = [None] * 364
        for rule, indices in groups.items():
            for i in indices:
                if not 0 <= i < 364 or rules[i] is not None:
                    raise ValueError("duplicate or invalid index")
                rules[i] = rule
        body = "".join(f"{k} {v}\n" for k, v in zip(names, rules, strict=True)).encode()
        if hashlib.sha256(body).hexdigest() != donors[tag]["recipe_sha256"]:
            raise ValueError("recipe mismatch " + tag)
        yield tag, body


def allocation(tag):
    source, _ = tag.split("-", 1)
    inventory = {
        "BF16": {2: "b2", 3: "b3", 4: "b4", 5: "b5"},
        "NVFP4": {3: "nt3", 4: "n4", 5: "n5"},
    }[source]
    row = load("allocation")[tag]
    order = load("recipes")["order"]
    if row["bytes"] != load("quality")[tag]["bytes"] or row["bytes"] > row["limit"]:
        raise ValueError("size mismatch")
    return inventory[min(inventory)], {
        k: inventory[int(i)] for k, i in zip(order, row["map"], strict=True)
    }


def replay_selection(tag):
    """Recompute the byte-constrained mix from frozen per-projection development losses."""
    base, expected = allocation(tag)
    tier = tag.split("-", 1)[1]
    row = load("allocation")[tag]
    dev, pins = load("development"), load("donors")
    candidates = [k for k in pins if k[0] == base[0]]
    costs, losses, allowed = {}, {}, {}
    for k in candidates:
        r = dev[k]
        if r["sha256"] != pins[k]["sha256"] or r["fixed"] != dev[base]["fixed"]:
            raise ValueError("incompatible development panel")
        costs[k] = dict(zip(expected, r["sizes"], strict=True))
        losses[k] = {
            key: v * v for key, v in zip(expected, r["relative_l2"], strict=True)
        }
    for key in expected:
        if tier == "IQ4R":
            bits = (4, 5)
        elif key.split(".")[2] in ("attn_k", "attn_v", "attn_output"):
            bits = (3,)
        elif tier == "IQ3R-S":
            bits = (2, 3, 4)
        else:
            bits = (2, 3) if tier.startswith("IQ2") else (3, 4)
        allowed[key] = [k for k in candidates if int(k[-1]) in bits]
    selected = {
        key: min(opts, key=lambda k: (costs[k][key], losses[k][key]))
        for key, opts in allowed.items()
    }
    size = dev[base]["fixed"] + sum(costs[k][key] for key, k in selected.items())
    while True:
        moves = []
        for key, old in selected.items():
            for k in allowed[key]:
                delta = costs[k][key] - costs[old][key]
                gain = losses[old][key] - losses[k][key]
                if delta <= 0 or size + delta > row["limit"] or gain <= 0:
                    continue
                if any(
                    costs[o][key] == costs[k][key] and losses[o][key] < losses[k][key]
                    for o in allowed[key]
                ):
                    continue
                moves.append((gain / delta, key, k, delta))
        if not moves:
            break
        _, key, k, delta = max(moves)
        selected[key] = k
        size += delta
    if size != row["bytes"] or selected != expected:
        raise ValueError("allocation replay differs for " + tag)
    return size


def rebuild(tag, directory, vocab, dest):
    if dest.suffix != ".rad" or not __debug__:
        raise ValueError("use a new .rad destination and normal Python assertions")
    replay_selection(tag)
    source = tag.split("-")[0]
    expected = load("quality")[tag]
    base, selection = allocation(tag)
    donors = load("donors")
    meta = json.loads((vocab / "manifest.json").read_text())
    if {k: v["sha256"] for k, v in meta.items()} != load("vocabulary")[source]:
        raise ValueError("wrong vocabulary")
    opened = {}
    for name in {base, *selection.values()}:
        path = directory / (name + ".rad")
        if (
            Path(str(path) + ".journal").exists()
            or digest(path) != donors[name]["sha256"]
        ):
            raise ValueError("unfinished or mismatched donor " + name)
        opened[name] = Rad(path)
    low = opened[base]
    compose(
        low,
        low,
        vocab,
        set(),
        dest,
        overrides={k: opened[v] for k, v in selection.items()},
        expected_sha=expected["sha256"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify")
    sub.add_parser("recipes").add_argument("out", type=Path)
    p = sub.add_parser("build")
    p.add_argument("tag", choices=sorted(load("allocation")))
    for arg in ["directory", "vocab", "dest"]:
        p.add_argument(arg, type=Path)
    args = parser.parse_args()
    if args.cmd == "verify":
        dict(recipes())
        for tag in load("allocation"):
            print(tag, replay_selection(tag))
    elif args.cmd == "recipes":
        args.out.mkdir()
        for tag, data in recipes():
            (args.out / (tag + ".recipe")).write_bytes(data)
    else:
        rebuild(args.tag, args.directory, args.vocab, args.dest)
