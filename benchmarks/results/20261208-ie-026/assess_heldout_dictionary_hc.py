"""Certify the packed block-zero MLP HyperConnection down projection."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from assess_heldout_dictionary_gdn import PLACEMENTS
from assess_heldout_dictionary_gdn_candidate import assess as assess_gdn
from assess_heldout_qsa7 import capture, certified_tiles
from assess_successor_stock_holdout import read
from replay_qsa3_qkv import digest
from replay_qwen4_hc_projection import load_weight

COLUMN_REGIONS = {"low_rank": slice(0, 256), "injection": slice(256, 260), "padding": slice(260, 272)}


def differences(left, right):
    return {region: np.count_nonzero(left[:, columns] != right[:, columns], axis=1).tolist()
            for region, columns in COLUMN_REGIONS.items()}


def assess(root, stock, gdn_arithmetic, gdn_baseline, checkpoint, plan=None):
    preceding = assess_gdn(root, stock, gdn_arithmetic)
    baseline = read(gdn_baseline)
    if json.loads(json.dumps(preceding["ranks"])) != baseline["ranks"]:
        raise ValueError("HyperConnection probe changed the causal GDN result")
    weight, components = load_weight(checkpoint, layer=0, branch="mlp")
    weight_sha = digest(weight)
    observer = root / "panel-1/observer"
    result = {}
    archives = {}
    for rank in (0, 1):
        frames = [capture(observer, rank, *layout, weight_sha, family="hc0-mlp", kind="down")
                  for layout in PLACEMENTS]
        opening, solo = frames[0]
        input_sha = digest(solo["input"])
        if any(identity != opening or digest(frame["input"]) != input_sha for identity, frame in frames):
            raise ValueError("packed HC arithmetic comparison lost identical authenticated operands")
        tiles = list(certified_tiles(solo["input"].view(torch.uint16).numpy(),
                                     weight.view(torch.uint16).numpy()))
        exact = np.concatenate([part for _, part, _ in tiles])
        exact_tensor = torch.from_numpy(exact.copy()).view(torch.bfloat16)
        solo_words = solo["stock"].view(torch.uint16).numpy()
        cases = []
        for (step, slot, rows), (_, frame) in zip(PLACEMENTS, frames, strict=True):
            native = frame["stock"].view(torch.uint16).numpy()
            cases.append(dict(step=step, slot=slot, rows=rows, stock_sha256=digest(frame["stock"]),
                              stock_vs_solo=differences(native, solo_words),
                              stock_vs_exact=differences(native, exact)))
        result[rank] = dict(input_sha256=input_sha, weight_sha256=weight_sha,
                            exact_sha256=digest(exact_tensor), certified_words=exact.size,
                            integer_fallbacks=sum(count for _, _, count in tiles), cases=cases)
        archives[rank] = (exact.tobytes(), opening)
    if plan is not None:
        plan.mkdir(mode=0o700)
        metadata = {}
        for rank, (raw, opening) in archives.items():
            cell = result[rank]
            metadata[rank] = {key: cell[key] for key in ("input_sha256", "weight_sha256", "exact_sha256")}
            metadata[rank].update(witness=opening, stock_by_step={
                str(case["step"]): case["stock_sha256"] for case in cell["cases"]
            })
            write_private(plan / f"hc0-rank-{rank}.raw", raw)
        write_private(plan / "hc0-reference.json", json.dumps(metadata, sort_keys=True).encode())
    return dict(ranks=result, checkpoint_components=components, restored_stream=preceding["restored_stream"],
                observer_off_positions_exact=preceding["observer_off_positions_exact"])


def write_private(path, payload):
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "stock", "gdn_arithmetic", "gdn_baseline", "checkpoint"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(assess(args.root, args.stock, args.gdn_arithmetic, args.gdn_baseline,
                            args.checkpoint, args.plan), indent=2))
