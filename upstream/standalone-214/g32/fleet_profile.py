"""Preview the two-model native host tier. Never starts a process or prints keys."""

import argparse
import hashlib
import json
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ENGINE = "78e2357aa1e04c9608249176c623d32ce8c5183ef5272ba3dd94177c2ad0ff95"
EDITED = "ffea8fe61ad787a5e3f75fe1b99fe270d96f286808546cf0ee94b0f3c1743d34"
GIB = 1 << 30


def identity(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def profile(root, available, digest=identity):
    """Native layout only. The caller owns PCI checks, launch policy and cgroups."""
    pins = json.loads((HERE / "assets.json").read_text())
    config = yaml.safe_load((root / "fleet.yaml").read_text())
    if available < 54 * GIB or digest(root / "radiance") != ENGINE:
        raise ValueError(
            "require 54 GiB available and the verified TP2 fleet executable"
        )
    for rel, pin in pins["files"].items():
        if rel.startswith("hip/radiance_home/"):
            if digest(root / "home" / rel.split("/", 2)[2]) != pin:
                raise ValueError("mismatched fleet plugin")
    models = config["models"]
    if len(models) != 2 or config["scheduler"]["max-in-flight"] != 32:
        raise ValueError("require a shared C32 fleet")
    limits = {entry.get("max-model-len") for entry in models.values()}
    if limits not in ({262144}, {524288}):
        raise ValueError("require matching 256K or 512K model limits")
    seen = set()
    for entry in models.values():
        sha = digest(Path(entry["model"]))
        if (
            sha not in (pins["model"], EDITED)
            or sha in seen
            or "weight-sidecar" in entry
        ):
            raise ValueError("require one verified base and one complete edited file")
        seen.add(sha)
        primary = sha == pins["model"]
        required = {
            "tp": 2,
            "tp-wire": "exact",
            "flex": True,
            "preload": True,
            "kv-cache-dtype": "i8",
            "kv-streaming": "off",
            "vision-tower-placement": "disk",
            "mm-max-patches": 4096,
            "num-speculative-tokens": 15,
            "draft-short-from": 3,
            "max-num-seqs": 32,
            "max-num-batched-tokens": 1024 if primary else 4096,
            "checkpoint-policy": "tip-only",
            "checkpoint-slots": 40 if primary else 8,
            "prefix-cache-mib": 30720 if primary else 1024,
        }
        for key, expected in required.items():
            if entry.get(key) != expected:
                raise ValueError(f"outside the measured fleet profile at {key}")
    return {"RAD_MUSE_GLOBAL_KV": "g32", "RAD_MUSE_FLEET_HOST_MIB": "512"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    args = parser.parse_args()
    free = next(
        int(s.split()[1]) * 1024
        for s in Path("/proc/meminfo").read_text().splitlines()
        if s.startswith("MemAvailable:")
    )
    print(json.dumps(profile(args.native, free)))
