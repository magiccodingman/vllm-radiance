"""Build a separate BF16 materialization of the official W4A16 assistant."""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

from meta_muse import Shards
from packed import decode


def expand(src, out):
    rev = (src / "REVISION").read_text().strip()
    nv = {
        "29586efd3008f8df8f0c6fd573ec283e3cd85e43": True,
        "1966a87abdb368b106ae19d1382667ecf6d0b928": False,
    }[rev]
    sh = Shards(src, nv)
    cfg = json.loads((src / "config.json").read_text())
    cfg.pop("quantization_config", None)
    weights = {}
    for key in sh.files:
        if key.endswith(".weight_scale"):
            name = key.removesuffix(".weight_scale")
            q, s, z = sh.block(name)
            w = torch.empty(q.shape[0], 2 * q.shape[1], dtype=torch.bfloat16)
            for i in range(0, len(q), 256):
                a = slice(i, i + 256)
                w[a] = decode(q[a], s[a], None if z is None else z[a])
            if not w.isfinite().all():
                raise ValueError(key)
            weights[name + ".weight"] = w
        elif (
            not key.endswith((".weight_packed", ".weight_offset", ".weight_scale_2"))
            and key.removesuffix(".weight") + ".weight_scale" not in sh.files
        ):
            weights[key] = sh.get(key)
    if len(sh.files) - len(weights) != 2 * 36:
        raise ValueError(len(weights))
    out.mkdir()
    save_file(
        weights,
        out / "model.safetensors",
        metadata={"format": "pt", "source_revision": rev},
    )
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    (out / "source-revision").write_text(rev + "\n")


if __name__ == "__main__":
    expand(*map(Path, sys.argv[1:]))
