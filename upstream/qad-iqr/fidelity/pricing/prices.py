"""Matched IQ3R whole-projection swaps. Run under env with source on PYTHONPATH."""

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from copy import copy
from functools import lru_cache
from pathlib import Path

from compose import Rad, align

from repack import make

OLD = Path("/old")
LAB = Path("/v5")
BASE = "IQ3R-plus.rad"
LOW = "Muse-Glimmer-1.5-30B-INT4-QAD-IQ3R-S-V4.rad"
HIGH = "INT4-screen4.rad"
KV = "IQ4R-plus.rad"
WIDE = "mixed.rad"
BASE_SHA = "652844024fe13109ec76fd57267b2ae4b854da09a0eef53542cfa7078c06a289"
BASE_BYTES = 12428255232


@lru_cache(None)
def donor(name):
    if name not in (BASE, LOW, HIGH, KV, WIDE):
        raise ValueError(name)
    return Rad(OLD / name)


def width(d, key):
    return int(d.string(d.items[key][2]).split("codes=u")[1][0])


def validate(patch):
    b = donor(BASE)
    if b.h[1] != BASE_BYTES:
        raise ValueError("baseline size")
    delta = 0
    for key, name in patch.items():
        if not re.fullmatch(
            r"blk\.\d+\.(attn_gate|attn_q|ffn_down|ffn_gate_up|attn_k|attn_v|attn_output)\.weight",
            key,
        ):
            raise ValueError(key)
        d = donor(name)
        old, new = b.items[key], d.items[key]
        if old[4:15] != new[4:15] or new[14] < 4:
            raise ValueError(key)
        before, after = width(b, key), width(d, key)
        if name == WIDE:
            if key.split(".")[2] != "attn_output" or before != 5 or after not in (6, 7):
                raise ValueError(key)
        elif (before, after) != {LOW: (4, 3), HIGH: (3, 4), KV: (4, 5)}[name]:
            raise ValueError((key, before, after))
        if (name == KV) != (key.split(".")[2] in ("attn_k", "attn_v")):
            raise ValueError(key)
        delta += align(new[17]) - align(old[17])
    if delta != 0:
        raise ValueError(f"budget drift {delta}")
    return patch


@lru_cache(None)
def scores():
    reports = []
    for name in ("donor3", "screen4"):
        data = json.loads((LAB / f"reports/INT4-{name}-sensitivity.json").read_text())
        if data["kind"] != "INT4" or len(data["layers"]) != 52:
            raise ValueError(name)
        reports.append(data["layers"])
    gains = {}
    plan = LAB / "manifests/INT4-donor3-plan.jsonl"
    for entry in map(json.loads, plan.read_text().splitlines()):
        key = entry["name"]
        if key.startswith("blk.") and donor(BASE).items[key][14] >= 4:
            i = int(key.split(".")[1])

            def err(layers, i=i, entry=entry):
                layer = layers[i]
                if layer["layer"] != i:
                    raise ValueError(i)
                e = layer["isolated_projection_l2"]
                return sum(
                    e[p["tensor"].split(f"layers.{i}.")[1][:-7]] ** 2
                    * p["shape"][0]
                    / entry["shape"][0]
                    for p in entry["pieces"]
                )

            gains[key] = err(reports[0]) - err(reports[1])
    if len(gains) != 364:
        raise ValueError("unexpected number of projections")
    return gains


def proposals():
    gains = scores()
    b = donor(BASE)

    def choose(kinds, name):
        expected = 3 if name == HIGH else 4
        rows = [
            key
            for key in gains
            if key.split(".")[2] in kinds
            and width(b, key) == expected
            and width(donor(name), key) == 7 - expected
        ]
        return sorted(rows, key=lambda k: (gains[k], k), reverse=name == HIGH)

    def swap(up, down, name=HIGH):
        if len(set(up + down)) != len(up) + len(down):
            raise ValueError("duplicate change")
        return validate({**dict.fromkeys(up, name), **dict.fromkeys(down, LOW)})

    gu = ["ffn_gate_up"]
    down = ["ffn_down"]
    attention = ["attn_gate", "attn_q"]
    out = {"control": {}}
    for count in [1, 4, 8]:
        out[f"gate{count}"] = swap(
            choose(gu, HIGH)[:count], choose(down, LOW)[: 2 * count]
        )
        out[f"down{count}"] = swap(
            choose(down, HIGH)[: 2 * count], choose(gu, LOW)[:count]
        )
    for name, kinds in [("attn", attention), ("ffn", gu), ("downonly", down)]:
        out[name] = swap(choose(kinds, HIGH)[:6], choose(kinds, LOW)[:6])
    out["query"] = swap(choose(["attn_q"], HIGH)[:8], choose(["attn_gate"], LOW)[:8])
    out["agates"] = swap(choose(["attn_gate"], HIGH)[:8], choose(["attn_q"], LOW)[:8])
    types = json.loads((OLD / "INT4/config.json").read_text())["text_config"][
        "layer_types"
    ]
    # For 5-bit KV, 4-bit residual error is a heuristic for potential benefit.
    kv = [k for k in gains if k.split(".")[2] in ("attn_k", "attn_v")]
    reports = json.loads((LAB / "reports/INT4-screen4-sensitivity.json").read_text())[
        "layers"
    ]

    def residual(k):
        i = int(k.split(".")[1])
        label = "self_attn." + k.split(".")[2][-1] + "_proj"
        return reports[i]["isolated_projection_l2"][label]

    kv.sort(key=lambda k: (residual(k), k), reverse=True)
    for count in [16, 48, 96]:
        out[f"kv{count}"] = swap(kv[:count], choose(attention, LOW)[: count // 16], KV)
    for sub in ["k", "v"]:
        out[sub + "48"] = swap(
            [k for k in kv if ".attn_" + sub + "." in k][:48],
            choose(attention, LOW)[:3],
            KV,
        )
    full = [k for k in kv if types[int(k.split(".")[1])] == "full_attention"]
    out["global"] = swap(
        (full + [k for k in kv if k not in full])[:32], choose(attention, LOW)[:2], KV
    )
    keys = [k for k in kv if ".attn_k." in k]
    gates = choose(["attn_gate"], LOW)
    queries = choose(["attn_q"], HIGH)
    for count in (16, 32, 48):
        out[f"keys{count}"] = swap(keys[:count], gates[: count // 16], KV)
    for count in (4, 8, 12):
        if len(gates) >= count + 3 and len(queries) >= count:
            out[f"joint{count}"] = validate(
                {**out["keys48"], **swap(queries[:count], gates[3 : 3 + count])}
            )
    rng = random.Random(9171)
    out["random4"] = swap(
        rng.sample(choose(gu, HIGH), 4), rng.sample(choose(down, LOW), 8)
    )
    return out


def selection(name):
    patches = proposals()
    if name.startswith("priced_"):
        ledger = json.loads(Path("evaluation/exchanges.json").read_text())
        return validate(ledger[name.removeprefix("priced_")])
    parts = name.split("+")
    patch = {}
    for label in parts:
        if patch.keys() & patches[label].keys():
            raise ValueError("overlapping replacements")
        patch.update(patches[label])
    return validate(patch)


def overlay(candidate, name):
    """Return a virtual IQ3R candidate with the same Candidate.read contract."""
    import numpy as np

    if candidate.sha != BASE_SHA or candidate.kind != "INT4":
        raise ValueError("wrong control")
    patch = selection(name)
    result = copy(candidate)
    sources = {}
    for filename in set(patch.values()):
        item = copy(candidate)
        item.obj = donor(filename)
        item.data = np.memmap(item.obj.path, dtype="u1", mode="c")
        sources[filename] = item

    def read(key):
        return (sources[patch[key]] if key in patch else candidate).read(key)

    result.read = read
    result.reader_for = lambda key: sources[patch[key]] if key in patch else candidate
    identity = hashlib.sha256(BASE_SHA.encode())
    for key, filename in sorted(patch.items()):
        d = donor(filename)
        r = d.items[key]
        identity.update(key.encode())
        identity.update(d.enc(r))
        payload = memoryview(sources[filename].data)[r[16] : r[16] + r[17]]
        if len(payload) != r[17] or not payload:
            raise ValueError(f"truncated weight {key}")
        identity.update(payload)
    result.sha = "virtual-" + identity.hexdigest()
    result.path = Path("virtual-" + name + ".rad")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?")
    parser.add_argument("--build", type=Path)
    args = parser.parse_args()
    if args.name is None:
        if args.build:
            parser.error("supply a candidate name")
        for label, patch in proposals().items():
            print(label, len(patch), dict(Counter(k.split(".")[2] for k in patch)))
    else:
        patch = selection(args.name)
        print(json.dumps(patch, sort_keys=True, indent=2))
        if args.build:
            if args.build.suffix != ".rad" or args.build.with_suffix(".json").exists():
                raise ValueError("use a fresh .rad destination")
            make(OLD / BASE, args.build, {k: donor(v) for k, v in patch.items()})
            if args.build.stat().st_size != BASE_BYTES:
                raise ValueError("size mismatch")
