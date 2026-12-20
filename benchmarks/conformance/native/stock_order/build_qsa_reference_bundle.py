"""Create a digest-pinned manifest from previously validated per-layer seals."""
import argparse
from hashlib import sha256
from pathlib import Path

from qwen_r9700_lab.qsa_reference_bundle import LAYERS, build_bundle, encode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--image", required=True)
    args = parser.parse_args()
    payload = encode(build_bundle(args.directory, args.image, LAYERS))
    with args.output.open("xb") as stream:
        stream.write(payload)
    print(sha256(payload).hexdigest())
