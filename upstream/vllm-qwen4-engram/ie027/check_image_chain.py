"""Read-only IE027 package verification. Input is one Docker ID and layer array per line."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def verify(root, stages, records):
    previous = []
    for stage, line in zip(stages, records, strict=True):
        image, encoded = line.split(maxsplit=1)
        layers = json.loads(encoded)
        digest = hashlib.sha256("\n".join(layers).encode()).hexdigest()
        if (digest != stage["chain_sha256"] or image != stage["image"] or len(layers) != stage["layers"]
                or layers[-1] != stage["last_diff_id"]
                or (previous and layers[:-1] != previous)):
            raise ValueError(f"Image chain mismatch at {stage['name']}")
        context = root / stage.get("context", "mixed_qsa")
        for filename, expected in stage["files"].items():
            if hashlib.sha256((context / filename).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Build input changed: {filename}")
        previous = layers
    return stages[-1]["image"]


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    stages = json.loads((folder / "image-chain.json").read_text())
    names = [stage["name"] for stage in stages]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", choices=names, default="R61",
                        help="Last required stage, inclusive. Default preserves R111 verification.")
    args = parser.parse_args()
    print(verify(folder, stages[:names.index(args.through) + 1], sys.stdin))
