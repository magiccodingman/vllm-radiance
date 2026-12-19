"""Read-only IE027 package verification. Input is one Docker ID and layer array per line."""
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
        for filename, expected in stage["files"].items():
            if hashlib.sha256((root / filename).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Build input changed: {filename}")
        previous = layers
    return stages[-1]["image"]


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    stages = json.loads((folder / "image-chain.json").read_text())
    print(verify(folder / "mixed_qsa", stages, sys.stdin))
