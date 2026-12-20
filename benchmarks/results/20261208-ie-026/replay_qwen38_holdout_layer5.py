"""Run the existing normalization and convolution replays in one GPU lease."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from replay_qwen38_norm17 import replay


def run(root):
    norm = replay(root, position=12, layer=5, combined_capture=True)
    script = Path(__file__).with_name("replay_qwen38_conv_native.py")
    output = subprocess.run(
        [sys.executable, str(script), str(root), "--layer", "5", "--position", "12", "--single-row-r4d"],
        capture_output=True, text=True, check=True, timeout=100,
    )
    if output.stderr:
        print(output.stderr, file=sys.stderr, end="")
    return {"layer": 5, "position": 12, "normalization": norm, "convolution": json.loads(output.stdout)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(run(parser.parse_args().root), indent=2))
