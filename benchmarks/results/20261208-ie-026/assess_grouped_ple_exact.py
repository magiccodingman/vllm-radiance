"""Certify the captured merged PLE KV projection on the fixed held-out witness."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import torch

from assess_grouped_hc_down_exact import private_bytes
from assess_grouped_shared_causal import assess as assess_wires
from assess_grouped_shared_exact import verify_focal
from assess_ple_kv_reference import checkpoint_weight
from qwen_r9700_lab.dense_bf16_certificate import certified_tiles
from qwen_r9700_lab.natural_telemetry import exact_native_id
from replay_qwen4_hc_projection import digest


def read_matrix(root, part, rank, case, name, rows, columns):
    filename = f"heldout-ple-rank{rank}-case{case}-{name}.raw"
    if (part["file"], part["shape"]) != (filename, [rows, columns]):
        raise ValueError("PLE capture descriptor differs")
    size = rows * columns * 2
    raw = private_bytes(root / filename, size, size=size)
    if sha256(raw).hexdigest() != part["sha256"]:
        raise ValueError(f"PLE capture digest changed: {filename}")
    return np.frombuffer(raw, dtype="<u2").reshape(rows, columns)


def counts(a, b):
    return dict(key=int(np.count_nonzero(a[:, :8192] != b[:, :8192])),
                value=int(np.count_nonzero(a[:, 8192:] != b[:, 8192:])))


def assess(stock, trace, observed, shared_reference, model, plan_dir=None):
    wires = assess_wires(stock, observed, shared_reference, ple_bridge=True,
                         ple_internal=True, trace_control=trace)
    if len(wires["boundary_pairs"]) != 4 or any(
        row["first_difference"] != {"layer": 1, "stage": "ple-kv-projection"}
        for row in wires["boundary_pairs"]
    ):
        raise ValueError("frozen PLE projection boundary changed")
    weight = torch.cat((checkpoint_weight(model, "key", 8192), checkpoint_weight(model, "value", 2048)))
    weight_digest = digest(weight)
    weight_words = weight.view(torch.uint16).numpy()
    reference = canonical_input = None
    fallback = 0
    capture = observed / "capture"
    result = []
    cells = []
    for rank in (0, 1):
        file = capture / f"heldout-boundary-rank{rank}.jsonl"
        records = [json.loads(line) for line in file.read_text().splitlines()]
        for case, (sequence, rows, offset) in enumerate(((100, 128, 0), (2, 256, 0), (5, 256, 128))):
            owner = f"ie026-mhm-check-{sequence}"
            receipt = json.loads(private_bytes(capture / f"heldout-ple-rank{rank}-case{case}.json", 4096))
            if (not exact_native_id(receipt["request"], owner)
                    or (receipt["rank"], receipt["rows"], receipt["focal_start"],
                        receipt["weight_sha256"]) != (rank, rows, offset, weight_digest)):
                raise ValueError("PLE owner, geometry or loaded checkpoint digest changed")
            end = offset + 128
            data = read_matrix(capture, receipt["operand"], rank, case, "input", rows, 2048)[offset:end]
            output = read_matrix(capture, receipt["projection"], rank, case, "output", rows, 10240)[offset:end]
            for name, array in (("ple-dequantized", data), ("ple-kv-projection", output)):
                item, = [row for row in records if row["stage"] == name and exact_native_id(row["request"], owner)]
                verify_focal(item["history"], array)
            if reference is None:
                canonical_input = data
                chunks = []
                for columns in np.split(weight_words, 5):
                    tiles = list(certified_tiles(data, columns))
                    chunks.append(np.concatenate([words for _, words, _ in tiles]))
                    fallback += sum(n for _, _, n in tiles)
                reference = np.concatenate(chunks, axis=1)
            if not np.array_equal(data, canonical_input):
                raise ValueError("normalized PLE focal inputs disagree")
            if case == 0:
                solo = output
            cells.append(dict(rank=rank, rows=rows, offset=offset, operand=receipt["operand"]["sha256"],
                              projection=receipt["projection"]["sha256"]))
            result.append(dict(rank=rank, rows=rows, offset=offset,
                               stock_vs_solo=counts(output, solo), stock_vs_exact=counts(output, reference)))
    if plan_dir is not None:
        plan_dir.mkdir(mode=0o700, exist_ok=False)
        exact = reference.tobytes()
        plan = dict(source=observed.name, weight_sha256=weight_digest,
                    exact_sha256=sha256(exact).hexdigest(), cells=cells)
        for name, payload in (("kv.raw", exact), ("plan.json", json.dumps(plan).encode())):
            fd = os.open(plan_dir / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as file:
                file.write(payload)
    return dict(run=observed.name, frozen_wires_exact=True, identical_focal_inputs=True,
                weight_sha256=weight_digest, exact_sha256=sha256(reference.tobytes()).hexdigest(),
                exact_words=reference.size, integer_fallback_words=fallback, panels=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stock", "trace", "observed", "shared_reference", "model"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--plan-dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.stock, args.trace, args.observed, args.shared_reference, args.model, args.plan_dir), indent=2))
