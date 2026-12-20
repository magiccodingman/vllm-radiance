"""Recheck raw custody and then replay normalized BF16 inputs on CPU."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

here = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(here / "20261207-rad-dot-hcskinny-015"))
sys.path.insert(0, str(here / "20261207-rad-dot-hcfamily-010"))
from full_row import checkpoint_tensor, bf16_decode, bf16_round, schedule
from assess_family import main as assess_family

SITES = ("layer4_attention", "held_out_key")


def verify_bytes(blob, expected, length):
    if len(blob) != length or sha256(blob).hexdigest() != expected:
        raise ValueError("captured raw bytes fail custody")


def main(run, model, timestamp, oracle, layer4, family):
    if (run / "exit-status.txt").read_text().strip() != "0":
        raise ValueError("capture lease did not cleanly finish")
    expected = json.loads((run / "target/captures/frozen/prerequisite.json").read_text())
    old = json.loads(family.read_text())
    if assess_family(run, timestamp, oracle, layer4) != old:
        raise ValueError("capture changed frozen family assessment")
    key = "model.language_model.layers.4.attn_hyper_connection.input_mix_weight_down.weight"
    raw_weight = checkpoint_tensor(model, key)
    weight_sha = sha256(raw_weight).hexdigest()
    weight = bf16_decode(raw_weight).reshape(256, 8192)
    output = {"frozen_family_exact": True, "checkpoint_sha256": weight_sha, "sites": {}}
    root = run / "target/captures"
    for site in SITES:
        rows = {}
        for rank in range(2):
            name = f"custody-{site}-rank{rank}"
            receipt = json.loads((root / f"{name}.json").read_text())
            sizes = (1, 0) if site == "layer4_attention" else (1418, 1)
            if (receipt["site"], receipt["rank"], receipt["m"], receipt["row"], receipt["strides"]) != (site, rank, *sizes, [8192, 1]):
                raise ValueError("captured wrong witness layout")
            prior = expected[site]["receipts"][str(rank)]
            for k, v in prior.items():
                if receipt[k] != v:
                    raise ValueError("historical custody mismatch")
            replay = old["sites"]["layer4-attention"][str(rank)][0]
            if not receipt["exact"] or replay["weight_sha256"] != receipt["loaded_weight_sha256"] or replay["checkpoint"]["input_mix_weight_down.weight"] != weight_sha:
                raise ValueError("verified packed/checkpoint weights disagree")
            a, stock = [(root / f"{name}-{k}.bin").read_bytes() for k in ("input", "stock")]
            verify_bytes(a, prior["activation_sha256"], 16384)
            verify_bytes(stock, prior["exact_stock_sha256"], 512)
            predicted = bf16_round(schedule(bf16_decode(a), weight))
            truth = np.frombuffer(stock, dtype="<u2")
            indices = np.flatnonzero(predicted != truth).tolist()
            rows[str(rank)] = {
                **receipt, "cpu_sha256": sha256(predicted.tobytes()).hexdigest(),
                "cpu_full_row_exact": not indices, "differing_indices": indices,
            }
        output["sites"][site] = rows
    return output


if __name__ == "__main__":
    print(json.dumps(main(*map(Path, sys.argv[1:])), indent=2))
