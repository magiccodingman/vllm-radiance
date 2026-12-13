"""Bind held-out packed HC-down receipts and evaluate the independent BF16 reference."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import stat

import numpy as np

from qwen_r9700_lab.dense_bf16_certificate import certified_tiles
from qwen_r9700_lab.natural_telemetry import exact_native_id
from replay_qwen4_hc_projection import digest, load_weight

PARTS = {"low_rank": slice(0, 256), "injection": slice(256, 260), "padding": slice(260, 272)}


def private_bytes(path, limit, *, size=None):
    metadata = path.lstat()
    if (not stat.S_ISREG(metadata.st_mode) or metadata.st_mode & 0o077
            or not 0 < metadata.st_size <= limit or (size is not None and metadata.st_size != size)):
        raise ValueError(f"invalid private capture {path.name}")
    return path.read_bytes()


def tensors(root, rank, sequence, rows, offset, weight_digest):
    owner = f"ie026-mhm-check-{sequence}"
    result = []
    for field, width in (("normalized", 8192), ("packed_output", 272)):
        paths = list(root.glob(f"rank{rank}-cmpl-{owner}-0*-{field}.json"))
        if len(paths) != 1:
            raise ValueError(f"expected one {field} receipt for {owner} rank {rank}")
        path, = paths
        receipt = json.loads(private_bytes(path, 2048))
        if (not exact_native_id(receipt["request"], owner) or receipt["rank"] != rank
                or receipt["rows"] != rows or receipt["offset"] != offset
                or receipt["shape"] != [rows, width]):
            raise ValueError(f"geometry or owner changed in {path.name}")
        if field == "packed_output" and receipt["weight_sha256"] != weight_digest:
            raise ValueError(f"checkpoint and loaded packed weights differ on rank {rank}")
        size = rows * width * 2
        payload = private_bytes(path.with_suffix(".raw"), size, size=size)
        if sha256(payload).hexdigest() != receipt["sha256"]:
            raise ValueError(f"capture hash changed in {path.name}")
        result.append(np.frombuffer(payload, dtype="<u2").reshape(rows, width)[offset:offset + 128])
    return result


def partition_counts(left, right):
    return {name: int(np.count_nonzero(left[:, band] != right[:, band]))
            for name, band in PARTS.items()}


def assess(root, model):
    prior = json.loads((root / "decoder-assessment.json").read_text())
    if (prior["run"] != root.name or prior["wires_exact"] is not True
            or len(prior["boundary_pairs"]) != 4
            or any((x["first_difference"]["layer"], x["first_difference"]["stage"]) != (0, "hc-down")
                   for x in prior["boundary_pairs"])):
        raise ValueError("frozen wire and HC-down boundary fidelity required")
    weight, components = load_weight(model)
    weight_digest = digest(weight)
    words = weight.view(__import__("torch").uint16).numpy()
    observations = []
    reference = None
    inputs = None
    fallback = None
    for rank in (0, 1):
        solo, stock = tensors(root / "capture", rank, 100, 128, 0, weight_digest)
        if reference is None:
            inputs = solo
            tiles = list(certified_tiles(solo, words))
            reference = np.concatenate([tile for _, tile, _ in tiles])
            fallback = sum(count for _, _, count in tiles)
        if not np.array_equal(inputs, solo):
            raise ValueError("replicated solo operands differ across ranks")
        for sequence, offset in ((2, 0), (5, 128)):
            mixed, output = tensors(root / "capture", rank, sequence, 256, offset, weight_digest)
            if not np.array_equal(mixed, solo):
                raise ValueError("focal operand changed between solo and grouped")
            observations.append(dict(rank=rank, offset=offset,
                                     stock_solo_vs_grouped=partition_counts(stock, output),
                                     exact_vs_stock_solo=partition_counts(reference, stock),
                                     exact_vs_stock_grouped=partition_counts(reference, output)))
    return dict(run=root.name, packed_weight_sha256=weight_digest, components=components,
                exact_reference_sha256=sha256(reference.tobytes()).hexdigest(),
                exact_reference_words=reference.size, integer_fallback_words=fallback,
                identical_focal_inputs=True, observations=observations)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.root, args.model), indent=2))
