"""Fetch only pinned indexes and architecture metadata, into a new scratch directory."""

import urllib.request as u
from pathlib import Path

MODELS = {
    "Qwen/Qwen4-35B-A3B": "c93e56b88723044caa5fb44d752795e41f7a0cc8",
    "nvidia/Qwen4-35B-A3B-FP4-Local": "fffdb878884da620f04712f9f7c787ef8c5cd546",
    "nvidia/Qwen4-35B-A3B-NVFP4": "00b1f612ea8c24739c2fc38d010d92ce54349e22",
}
if __name__ == "__main__":
    for m, rev in MODELS.items():
        p = Path(m.split("/")[-1])
        p.mkdir(exist_ok=True)
        for f in ["model.safetensors.index.json", "config.json"]:
            with u.urlopen(
                f"https://huggingface.co/{m}/resolve/{rev}/{f}", timeout=30
            ) as response:
                (p / f).write_bytes(response.read())
