"""Print an observed server YAML and verify the bundle plus private plugins before use."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parent


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_config(name, variant):
    return (root / "profiles" / f"{name}-{variant}.yaml").read_text()


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("name", choices=["bf16", "iq8r", "fp8"])
    a.add_argument("variant", choices=["target", "draft"])
    a.add_argument("bundle", type=Path)
    a.add_argument("plugins", type=Path)
    o = a.parse_args()
    if (
        digest(o.bundle)
        != json.loads((root / "evidence" / f"{o.name}.json").read_text())["sha256"]
    ):
        raise SystemExit("Wrong bundle for this profile")
    for so, h in json.loads((root / "evidence/plugins.json").read_text()).items():
        if so == "nbscale.so" and o.name != "fp8":
            continue
        if digest(o.plugins / so) != h:
            raise SystemExit(
                f"Plugin mismatch {so}. Qualify a new build before updating its receipt."
            )
        folder = "architectures" if so == "llama_fp8.so" else "kernels"
        print(
            f"{(o.plugins / so).resolve()}:/opt/radiance/share/radiance/{folder}/{so}:ro",
            file=sys.stderr,
        )
    print(f"{o.bundle.resolve()}:/models/nanbeige.rad:ro", file=sys.stderr)
    print(load_config(o.name, o.variant), end="")


if __name__ == "__main__":
    main()
