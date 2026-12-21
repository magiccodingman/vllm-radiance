"""Read verified safetensors one projection at a time. Canonical order is HF."""

from pathlib import Path
import json, torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]


class Source:
    def __init__(self, kind):
        self.kind = kind
        self.path = ROOT / "checkpoints" / kind
        self.index = json.loads(
            (self.path / "model.safetensors.index.json").read_text()
        )["weight_map"]
        self.config = json.loads((self.path / "config.json").read_text())["text_config"]

    def read(self, key, rows=None):
        with safe_open(self.path / self.index[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key) if rows is None else f.get_slice(key)[rows]

    def raw(self, key, rows=None):
        if key + "_scale" not in self.index:
            return self.read(key, rows), None, None
        if self.kind == "INT4":
            return tuple(
                self.read(key + s, rows) for s in ("_packed", "_scale", "_offset")
            )
        if self.kind == "NVFP4":
            return (
                self.read(key, rows),
                self.read(key + "_scale", rows),
                self.read(key + "_scale_2"),
            )
        raise ValueError(key)

    def get(self, key, device="cpu", rows=None):
        if not key.startswith(("model.language_model.", "lm_head.")):
            raise ValueError("text only")
        w, s, t = self.raw(key, rows)
        if s is None:
            assert w.dtype == torch.bfloat16
            return w.to(device)
        return unpack(self.kind, w.to(device), s.to(device), t.to(device))


def unpack(kind, w, s, t):
    assert w.ndim == 2 and w.element_size() == 1
    w = w.view(torch.uint8)
    q = torch.stack((w & 15, w >> 4), -1).reshape(w.shape[0], s.shape[1], -1)
    if kind == "INT4":
        assert (
            q.shape[-1] == 256
            and s.shape == t.shape
            and s.dtype == t.dtype == torch.float16
        )
        x = (q.float() + t.float().unsqueeze(-1)) * s.float().unsqueeze(-1)
    elif kind == "NVFP4":
        assert (
            q.shape[-1] == 16
            and s.dtype == torch.float8_e4m3fn
            and t.numel() == 1
            and t.dtype == torch.float32
        )
        lut = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
            device=w.device,
        )
        x = lut[q.long()] * s.float().unsqueeze(-1) * t.float().reshape(())
    else:
        raise ValueError(kind)
    return x.flatten(1).bfloat16()
