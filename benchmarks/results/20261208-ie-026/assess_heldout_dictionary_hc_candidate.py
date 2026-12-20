"""Verify the position-49 causal HC substitution and downstream logits."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from assess_heldout_dictionary_gdn import PLACEMENTS
from assess_heldout_dictionary_gdn_candidate import assess as assess_gdn, fingerprint
from assess_heldout_qsa7 import capture
from assess_successor_stock_holdout import read


def assess(root, stock, gdn, hc, *, placements=PLACEMENTS):
    report = assess_gdn(root, stock, gdn, placements=placements)
    baseline = read(hc)["ranks"]
    observer = root / "panel-1/observer"
    for rank in (0, 1):
        reference = baseline[str(rank)]
        raw = (observer / f"hc0-rank-{rank}.raw").read_bytes()
        if len(raw) != 4 * 272 * 2 or hashlib.sha256(raw).hexdigest() != reference["exact_sha256"]:
            raise ValueError("HC reference rows failed authentication")
        for layout, stock_case in zip(placements, reference["cases"], strict=True):
            step, slot, rows = layout
            _, frame = capture(observer, rank, *layout, reference["weight_sha256"], family="hc0-mlp", kind="down")
            inputs = frame["input"].view(-1).view(torch.uint8).numpy().tobytes()
            native = frame["stock"].view(-1).view(torch.uint8).numpy().tobytes()
            if (hashlib.sha256(inputs).hexdigest() != reference["input_sha256"]
                    or hashlib.sha256(native).hexdigest() != stock_case["stock_sha256"]):
                raise ValueError("live HC candidate changed the stock operands or projection")
            start = 3 * 272 * 2
            stop = start + 256 * 2
            effective = native[:start] + raw[start:stop] + native[stop:]
            receipt = read(observer / f"dictionary-hc-causal-rank-{rank}-step-{step:03}.json")
            if receipt != dict(rank=rank, step=step, slot=slot, rows=rows, position=49,
                               exact_sha256=reference["exact_sha256"], preserved_rows_and_injection=True,
                               effective_sha256=hashlib.sha256(effective).hexdigest()):
                raise ValueError("live causal HC receipt disagrees with independent masked reconstruction")
            row_size = 272 * 2
            hashes = [hashlib.sha256(effective[i:i + row_size]).hexdigest()
                      for i in range(0, len(effective), row_size)]
            if fingerprint(observer, rank, step, slot, "successor.layer0.mlp.down_effective") != hashes:
                raise ValueError("packed result failed row, injection, or padding identity")
    return report


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "stock", "gdn", "hc"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(assess(args.root, args.stock, args.gdn, args.hc), indent=2))
