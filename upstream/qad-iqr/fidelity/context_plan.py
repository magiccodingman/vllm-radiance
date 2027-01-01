"""Build or verify the exact same-width 3-bit substitution set on IQ3R."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from compose import Rad, transfer
from grids import digest

from pricing.prices import BASE, BASE_BYTES, BASE_SHA, OLD, width
from repack import make

KEYS = {"attn_q", "attn_gate", "ffn_down", "ffn_gate_up"}
DIR = Path("/models")
PLAN = Path("manifests/context3.json")


def main(action):
    base = Rad(OLD / BASE)
    if digest(base.path) != BASE_SHA:
        raise ValueError("wrong baseline")
    keys = [k for k in base.items if k.startswith("blk.") and k.split(".")[2] in KEYS]
    assert len(keys) == 208
    used = [k for k in keys if width(base, k) == 3]
    assert all(width(base, k) == 4 for k in set(keys) - set(used))
    recipe = Path("recipes/context3.recipe")
    assert (
        hashlib.sha256(recipe.read_bytes()).hexdigest()
        == "8c83181012593e786a986c6a98d53cdc90613fa461af8b0598099493d9a88e29"
    )
    plan = {
        "base": BASE_SHA,
        "used": sorted(used),
        "deferred": sorted(set(keys) - set(used)),
    }
    print(Counter((k.split(".")[2], width(base, k)) for k in keys), flush=True)
    if action == "plan":
        with PLAN.open("x") as f:
            json.dump(plan, f, indent=2)
        with Path("manifests/context3.defer").open("x") as f:
            for k in plan["deferred"]:
                print(k, file=f)
        return
    assert json.loads(PLAN.read_text()) == plan
    path = DIR / "context3.rad"
    assert not path.with_suffix(".rad.journal").exists()
    assert digest(path) == Path("manifests/context3.sha256").read_text().split()[0]
    d = Rad(path)
    assert d.meta.get("radiance.rtn-without-calib") in [(1, 0), (2, "0")]
    assert {k for k in d.items if d.items[k][14] > 1} == set(used)
    for k in used:
        a, b = base.items[k], d.items[k]
        assert a[4:15] == b[4:15] and a[17] == b[17] and base.enc(a) == d.enc(b), k
    out = DIR / "ctx3.rad"
    if action == "assemble":
        make(base.path, out, dict.fromkeys(used, d))
    x = Rad(out)
    assert x.h[1] == BASE_BYTES and set(x.items) == set(base.items)
    rec = json.loads(out.with_suffix(".json").read_text())
    with out.open("rb") as f:
        for k, r in x.items.items():
            src = d if k in used else base
            assert x.enc(r) == src.enc(src.items[k])
            with src.path.open("rb") as g:
                sha = transfer(g, *src.items[k][16:18])
            assert rec["weights"][k] == [src.path.name, sha]
            assert transfer(f, *r[16:18]) == sha
    print("matched", len(x.items), len(used), digest(out), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("plan", "assemble", "verify"))
    main(p.parse_args().action)
