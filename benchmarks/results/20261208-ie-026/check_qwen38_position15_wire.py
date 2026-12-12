"""Require independent marked and unmarked frozen score wires in a matched off/on/on/off panel."""

import argparse
import json
from pathlib import Path
from check_qwen38_control_fidelity import marked
from original import FIXTURES, digest, complete

CHECKS = {
    "control": "6f28eb7f129b0e73453f1cadbdd2b432c4358dde882b10488e81efe9ac2d4282",
    "mtp": "b00b67042204e5d3c99d6e39ed4b533c2a9c76ccfa03095ce020fb47e756d703",
}


def run(mode, output, archive, *, all_off=False, first_on=False):
    if first_on and (all_off or mode != "mtp"):
        raise ValueError("first-on requires independent MTP worker")
    prompt = FIXTURES[0]
    if (
        digest(prompt)
        != "6c2fafeda1863808856c7bcc0f97ff50421ebe8581d822930329a940a7e15e41"
    ):
        raise ValueError("fixture changed")
    stock = json.loads((archive / f"{mode}.private.json").read_bytes())[digest(prompt)][
        "initial"
    ]
    toggle = output.parent / "capture" / mode / "position15-enabled"
    if toggle.exists():
        raise ValueError("stale toggle")
    with output.open("x", buffering=1) as out:
        middle = ("off",) * 4 if all_off else ("off", "on", "on", "off")
        if first_on:
            middle = ("on",)
        for arm in ("before", *middle, "after"):
            if arm == "on":
                toggle.touch(exist_ok=False)
            try:
                value = (
                    complete(prompt)[1]
                    if arm in ("before", "after")
                    else marked(prompt)
                )
            finally:
                if arm == "on":
                    toggle.unlink()
            expected = digest(stock) if arm in ("before", "after") else CHECKS[mode]
            observed = digest(value)
            valid = (
                set(value) == {"ids", "chosen", "top"}
                and all(len(v) == 48 for v in value.values())
                and observed == expected
            )
            print(
                json.dumps(
                    dict(
                        mode=mode,
                        arm=arm,
                        sha256=observed,
                        expected=expected,
                        exact=valid,
                    )
                ),
                file=out,
            )
            if not valid:
                raise ValueError("same-process wire drifted from frozen comparator")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=CHECKS)
    p.add_argument("output", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("--all-off", action="store_true")
    p.add_argument("--first-on", action="store_true")
    a = p.parse_args()
    run(a.mode, a.output, a.archive, all_off=a.all_off, first_on=a.first_on)
