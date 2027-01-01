"""Optional standalone Muse file for readers without weight-sidecar support."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
QAD = HERE.parent / "qad-iqr"
sys.path[:0] = [str(HERE / "sharing"), str(QAD), str(QAD / "fidelity")]

from compose import Rad, transfer
from grids import digest
from repack import make
from sidecar import NAMES, require
from trial535 import REGISTRY, verify


def export(base, side, dest):
    require(
        dest.suffix == ".rad"
        and not dest.exists()
        and not dest.with_suffix(".json").exists(),
        "need fresh .rad and .json destinations",
    )
    registry = json.loads(REGISTRY.read_text())
    tier, pin = verify(base, side, registry)
    donor = Rad(side)
    require(set(donor.items) == set(NAMES), "expected 36 edits")
    with tempfile.TemporaryDirectory(dir=dest.parent) as d:
        out = Path(d) / dest.name
        make(base, out, dict.fromkeys(NAMES, donor))
        rec = json.loads(out.with_suffix(".json").read_text())
        require(
            rec["sha256"] == digest(out)
            and digest(side) == pin
            and digest(base) == registry["bases"][tier]["sha256"],
            "files changed during export",
        )
        product = Rad(out)
        with out.open("rb") as f:
            for k, r in product.items.items():
                require(
                    transfer(f, r[16], r[17]) == rec["weights"][k][1],
                    f"weight mismatch {k}",
                )
        os.link(out.with_suffix(".json"), dest.with_suffix(".json"))
        os.link(out, dest)
        print(rec["sha256"], dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "sidecar", "output"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    export(a.base, a.sidecar, a.output)
