"""Prepare a separate Muse-only numerical tree, before any build."""

import argparse
from pathlib import Path

import prepare


def stage(repo, out, tp, *, returning=False, muse_g32=False):
    if muse_g32 and not returning:
        raise ValueError("Muse G32 requires the TP2 returning build")
    if returning and tp != 2:
        raise ValueError("returning agents require TP2")
    if tp not in (1, 2):
        raise ValueError("expected TP1 or TP2")
    prepare.prepare(repo, out)
    prepare.patch(out, "invariance.patch")
    prepare.patch(out, "wide-prefill.patch")
    prepare.patch(out, "anchored-attention.patch")
    if tp == 2:
        prepare.patch(out, "window-attention.patch")
        prepare.patch(out / "src", "junction.patch")
        prepare.patch(out / "src", "junction-tests.patch")
        prepare.patch(out, "junction-shared.patch")
        if returning:
            prepare.patch(out, "returning.patch")
            if muse_g32:
                prepare.patch(out, "muse-g32.patch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tp", type=int, choices=[1, 2], required=True)
    parser.add_argument(
        "--returning",
        action="store_true",
        help="Build the separate TP2 returning-agent core",
    )
    parser.add_argument(
        "--muse-g32",
        action="store_true",
        help="Include experimental fractional global KV for Muse",
    )
    args = parser.parse_args()
    stage(
        args.repo.resolve(),
        args.out.resolve(),
        args.tp,
        returning=args.returning,
        muse_g32=args.muse_g32,
    )
