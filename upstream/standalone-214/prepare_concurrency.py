"""Prepare a separate Muse-only numerical tree, before any build."""
import argparse
from pathlib import Path

import prepare


def stage(repo, out, tp):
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tp", type=int, choices=[1, 2], required=True)
    args = parser.parse_args()
    stage(args.repo.resolve(), args.out.resolve(), args.tp)
