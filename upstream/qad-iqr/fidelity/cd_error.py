"""One layer-7 coordinate-descent discriminator on the original calibration moment."""

import json
from pathlib import Path

import torch
from safetensors import safe_open

from candidate import Candidate
from refit.fit import gram


def main():
    key = "blk.7.attn_q.weight"
    name = "model.language_model.layers.7.self_attn.q_proj.weight"
    src = Path("/controls/INT4-unpacked")
    idx = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(src / idx[name], framework="pt", device="cpu") as f:
        w = f.get_tensor(name).float()
    root = Path("calibration/INT4-full")
    rec = json.loads((root / "complete.json").read_text())
    g = torch.from_numpy(
        gram(
            root / "gram.r0.blk.7.attn_q.bin",
            w.size(1),
            rec["layers"][7]["self_attn.q_proj"]["sha256"],
        )
    )

    def energy(x):
        return ((x @ g) * x).sum(dtype=torch.float64).item()

    total = energy(w)
    results = {}
    for tag in ["pilot_original", "cd7", "pilot_multi"]:
        c = Candidate("INT4", Path("/models") / (tag + ".rad"), True)
        assert c.sha == Path(f"manifests/{tag}.sha256").read_text().split()[0]
        if tag == "pilot_original":
            orig = c
        assert c.obj.enc(c.obj.items[key]) == orig.obj.enc(orig.obj.items[key])
        results[tag] = {
            "sha256": c.sha,
            "relative_energy": energy(c.read(key).float() - w) / total,
            "plane_byte_diffs": [
                int((a != b).sum())
                for a, b in zip(c.arrays(key), orig.arrays(key), strict=True)
            ],
        }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
