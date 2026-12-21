"""Materialize the official NVFP4 DFlash2 assistant in an isolated BF16 converter view."""

import json, hashlib, shutil
from weights import ROOT, unpack
from safetensors import safe_open
from safetensors.torch import save_file
import torch


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def decode(src):
    tensors = {}
    keys = set(src.keys())
    bases = {"fc.weight"} | {
        f"layers.{i}.{part}.weight"
        for i in range(5)
        for part in [
            "mlp.down_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
        ]
    }
    assert {k.removesuffix("_scale_2") for k in keys if k.endswith("_scale_2")} == bases
    for base in sorted(bases):
        names = [base + n for n in ("", "_scale", "_scale_2")]
        w, s, t = [src.get_tensor(n) for n in names]
        assert w.dtype == torch.uint8 and base in keys
        keys.difference_update(names)
        out = unpack("NVFP4", w, s, t)
        assert torch.isfinite(out).all()
        # Independent scalar decoding at both nibble parities and group boundaries.
        for i in (0, len(w) // 2, len(w) - 1):
            for j in (0, 1, 14, 15, 16, 17, 254, 255, 256, 257, out.shape[1] - 1):
                q = (int(w[i, j // 2]) >> (4 * (j % 2))) & 15
                val = (
                    [0, 0.5, 1, 1.5, 2, 3, 4, 6][q & 7]
                    * (-1 if q > 7 else 1)
                    * s[i, j // 16].float()
                    * t.float().reshape(())
                )
                assert out[i, j] == val.bfloat16()
        tensors[base] = out
    for k in sorted(keys):
        assert not k.endswith(("_packed", "_offset", "_scale"))
        tensors[k] = src.get_tensor(k)
    return tensors


def run():
    path = ROOT / "checkpoints/NVFP4-assistant"
    f = path / "model.safetensors"
    meta = json.loads((ROOT / "manifests/NVFP4-assistant.json").read_text())
    digest = sha(f)
    assert digest == next(
        x["lfs"]["sha256"] for x in meta["files"] if x["rfilename"] == f.name
    )
    cfg = json.loads((path / "config.json").read_text())
    assert (
        cfg["architectures"] == ["DFlash2DraftModel"]
        and cfg.pop("quantization_config")["quant_algo"] == "W4A16_NVFP4"
    )
    assert shutil.disk_usage(ROOT).free > 107 * 2**30
    with safe_open(f, framework="pt") as data:
        assert set(data.keys()) == set(
            json.loads((path / "model.safetensors.index.json").read_text())[
                "weight_map"
            ]
        )
        tensors = decode(data)
    dest = ROOT / "scratch/NVFP4-assistant-unpacked"
    dest.mkdir(exist_ok=True)
    assert not (dest / f.name).exists()
    (dest / "config.json").write_text(json.dumps(cfg, indent=2))
    tmp = dest / "draft.partial"
    save_file(tensors, tmp, metadata={"format": "pt"})
    with safe_open(tmp, framework="pt") as check:
        assert set(check.keys()) == set(tensors)
        for k, v in tensors.items():
            assert torch.equal(check.get_tensor(k), v)
    record = dict(
        revision=meta["sha"],
        source_sha256=digest,
        output_sha256=sha(tmp),
        bytes=tmp.stat().st_size,
        decoded=36,
        inventory={k: [str(v.dtype), list(v.shape)] for k, v in tensors.items()},
    )
    tmp.rename(dest / f.name)
    (ROOT / "manifests/NVFP4-assistant-unpacked.json").write_text(
        json.dumps(record, indent=2)
    )
    print(record["output_sha256"], len(tensors), record["bytes"])


if __name__ == "__main__":
    run()
