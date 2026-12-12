"""Bracket the numerically distinct target candidate with independently authenticated stock wires."""

import argparse
import json
from pathlib import Path
from original import FIXTURES, complete, digest
from check_qwen38_control_fidelity import marked
from check_qwen38_position15_wire import CHECKS


def run(mode, path, archive):
    prompt = FIXTURES[0]
    if (
        mode != "control"
        or digest(prompt)
        != "6c2fafeda1863808856c7bcc0f97ff50421ebe8581d822930329a940a7e15e41"
    ):
        raise ValueError("unexpected target fixture")
    stock = digest(
        json.loads((archive / "control.private.json").read_bytes())[digest(prompt)][
            "initial"
        ]
    )
    if stock != "b8e5b0202e2c0e05037885f25a02af4ed76f3b4734dddecb09a8877a8ee4b4e4":
        raise ValueError("unmarked target wire changed")
    folder = path.parent / "capture/control"
    observe = folder / "position15-enabled"
    change = folder / "pos15-target-apply"
    if observe.exists() or change.exists():
        raise ValueError("stale sentinel")
    reference = None
    with path.open("x", buffering=1) as out:
        for arm in ("before", "noop", "apply", "apply", "noop", "after"):
            scoped = arm in ("noop", "apply")
            if scoped:
                observe.touch(exist_ok=False)
            try:
                if arm == "apply":
                    change.touch(exist_ok=False)
                response = marked(prompt) if scoped else complete(prompt)[1]
            finally:
                if arm == "apply":
                    change.unlink()
                if scoped:
                    observe.unlink()
            actual = digest(response)
            if set(response) != {"ids", "chosen", "top"} or any(
                len(v) != 48 for v in response.values()
            ):
                raise ValueError("incomplete target response")
            expected = CHECKS[mode] if arm == "noop" else stock
            if arm == "apply" and reference is None:
                reference = actual
            expected = reference if arm == "apply" else expected
            print(
                json.dumps(dict(arm=arm, sha256=actual, exact=actual == expected)),
                file=out,
            )
            if actual != expected:
                raise ValueError("frozen control or repeated candidate wire changed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode")
    p.add_argument("path", type=Path)
    p.add_argument("archive", type=Path)
    a = p.parse_args()
    run(a.mode, a.path, a.archive)
