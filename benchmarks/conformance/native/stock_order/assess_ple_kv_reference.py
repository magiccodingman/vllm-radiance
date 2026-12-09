"""Certify the three live PLE projection rows against checkpoint BF16 weights."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from safetensors import safe_open
import torch

from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection

PLACEMENTS = {2718: 1294, 2725: 1301}
OFFSETS = (622, 880, 1137)
PREFIX = "model.language_model.layers.1.ple."


def checkpoint_weight(model, piece, width):
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    name = PREFIX + piece + "_proj.weight"
    with safe_open(model / index[name], framework="pt", device="cpu") as stream:
        value = stream.get_tensor(name)
    if value.shape != (width, 2048) or value.dtype != torch.bfloat16:
        raise ValueError("unexpected PLE checkpoint projection descriptor")
    return value


def load_frames(root, rank):
    """Read only bounded trusted scratch frames, with no arbitrary object unpickling."""
    frames = []
    for packed, first in PLACEMENTS.items():
        path = root / f"ple-kv-rank{rank}-m{packed}.pt"
        stat = path.stat()
        if stat.st_mode & 0o077 or stat.st_size > 13 * 1024**2:
            raise ValueError("PLE frame must be private and fit the capture budget")
        frame = torch.load(path, map_location="cpu", weights_only=True)
        if (frame["packed"], frame["rank"], frame["physical"], tuple(frame["offsets"])) != (
                packed, rank, first, OFFSETS):
            raise ValueError("PLE frame geometry or rank changed")
        expected = {"embeddings": (packed, 2048), "key": (3, 8192), "value": (3, 2048)}
        if any(frame[name].shape != shape or frame[name].dtype != torch.bfloat16
               for name, shape in expected.items()):
            raise ValueError("PLE frame has unsupported operands")
        frames.append(frame)
    return frames


def indices(left, right):
    return (left.view(torch.int16) != right.view(torch.int16)).sum(dim=1).tolist()


def assess(root, model):
    weights = {piece: checkpoint_weight(model, piece, width)
               for piece, width in (("key", 8192), ("value", 2048))}
    result = {}
    for rank in (0, 1):
        a, b = load_frames(root, rank)
        a_rows, b_rows = (f["embeddings"][[f["physical"] + row for row in OFFSETS]] for f in (a, b))
        if not torch.equal(a_rows.view(torch.int16), b_rows.view(torch.int16)):
            raise ValueError("focal embedding bytes do not match")
        result[str(rank)] = {}
        for piece, weight in weights.items():
            oracle, certs = certify_tiled_fp64_bf16_projection(a_rows, weight)
            result[str(rank)][piece] = dict(
                compared_words=oracle.numel(),
                rational_checks=sum(item["exact_rational_checks"] for item in certs),
                packed_word_differences=indices(a[piece], b[piece]),
                stock_vs_reference={str(f["packed"]): indices(f[piece], oracle) for f in (a, b)},
                reference_sha256=sha256(oracle.view(torch.uint8).numpy()).hexdigest(),
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture_dir", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.capture_dir, args.checkpoint), indent=2))
