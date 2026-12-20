"""CPU roundtrip and corruption checks inside the preview image."""
import tempfile
from pathlib import Path

import torch
from pack_cache import cached_bank


def build():
    return [
        {"bf16": torch.tensor([[i]], dtype=torch.bfloat16)}
        if i % 2
        else {
            "weight": (42, torch.tensor([i], dtype=torch.uint8)),
            "scale": (23, torch.tensor([255 - i], dtype=torch.uint8)),
        }
        for i in range(256)
    ]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        cold = cached_bank(tmp, "trial", build)
        warm = cached_bank(tmp, "trial", None)
        assert cold == warm
        (Path(tmp) / "trial" / "sha256").write_text("0" * 64)
        try:
            cached_bank(tmp, "trial", None)
        except ValueError as exc:
            assert "checksum" in str(exc)
        else:
            raise AssertionError("accepted corrupted receipt")
        print("cache-roundtrip-ok")
