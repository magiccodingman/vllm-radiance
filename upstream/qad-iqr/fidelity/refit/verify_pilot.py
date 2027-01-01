"""Compare pilot device-scale products against direct CPU float64 reference."""

import json
import struct
from pathlib import Path

import numpy as np
from fit import ROOT, decode, gram, ratio_numpy
from test_fit import Sample


def run():
    prior = Path("/v5/scratch/INT4-unpacked")
    model = Sample(Path("/old/IQ3R-plus.rad"))
    name = "blk.0.attn_k.weight"
    q = decode(model, name, 0, 256).astype(np.float64)
    key = model.plan[name]["pieces"][0]["tensor"]
    src = (
        prior
        / json.loads((prior / "model.safetensors.index.json").read_text())[
            "weight_map"
        ][key]
    )
    with src.open("rb") as file:
        (length,) = struct.unpack("<Q", file.read(8))
        rec = json.loads(file.read(length))[key]
    assert rec["dtype"] == "BF16" and tuple(rec["shape"]) == q.shape
    words = np.memmap(
        src,
        dtype="<u2",
        mode="r",
        offset=8 + length + rec["data_offsets"][0],
        shape=q.shape,
    )
    w = (words.astype("<u4") << 16).view("<f4").astype(np.float64)
    g = ROOT / "calibration/INT4-full"
    receipt = (
        g / "complete.json" if (g / "complete.json").exists() else g / "progress.json"
    )
    h = gram(
        g / "gram.r0.blk.0.attn_q.bin",
        6656,
        json.loads(receipt.read_text())["layers"][0]["self_attn.q_proj"]["sha256"],
    ).astype(np.float64)
    ratio = ratio_numpy(q, w, h)
    with np.load(ROOT / "refit/iq3-pilot.npz", allow_pickle=False) as patch:
        gpu = patch[name].astype(np.float64) / model.arrays(name)[1].view("<f4")
    np.testing.assert_allclose(gpu, ratio, rtol=1e-6, atol=0)
    print("max multiplier difference", np.max(np.abs(gpu - ratio)))
    for v in [q - w, gpu[:, None] * q - w, ratio[:, None] * q - w]:
        print("loss", ((v @ h) * v).sum())


if __name__ == "__main__":
    run()
