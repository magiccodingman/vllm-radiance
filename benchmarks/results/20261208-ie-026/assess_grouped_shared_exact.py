"""Verify captured shared-expert gate/up operands against the pinned checkpoint."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

from assess_grouped_hc_down_exact import private_bytes
from assess_grouped_moe_branches import assess as assess_branches, select
from qwen_r9700_lab.dense_bf16_certificate import certified_tiles
from replay_qwen4_hc_projection import digest


def checkpoint_weight(model, rank):
    import torch
    from safetensors import safe_open

    index = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]
    chunks = []
    for name in ("gate_proj", "up_proj"):
        key = f"model.language_model.layers.0.mlp.shared_expert.{name}.weight"
        with safe_open(model / index[key], framework="pt", device="cpu") as file:
            value = file.get_tensor(key)
        if tuple(value.shape) != (512, 2048) or value.dtype != torch.bfloat16:
            raise ValueError("shared checkpoint weight descriptor changed")
        chunks.append(value[rank * 256:(rank + 1) * 256])
    return torch.cat(chunks)


def matrix(root, part, rank, case, name, rows, columns):
    filename = f"heldout-shared-rank{rank}-case{case}-{name}.raw"
    if part["file"] != filename or part["shape"] != [rows, columns]:
        raise ValueError("invalid captured shared matrix descriptor")
    size = rows * columns * 2
    raw = private_bytes(root / filename, size, size=size)
    if sha256(raw).hexdigest() != part["sha256"]:
        raise ValueError(f"captured shared matrix digest changed: {filename}")
    return np.frombuffer(raw, dtype="<u2").reshape(rows, columns)


def verify_focal(history, focal):
    for block in history:
        a, b = block["start"], block["stop"]
        if sha256(focal[a:b].tobytes()).hexdigest() != block["sha256"]:
            raise ValueError("captured focal matrix differs from prior trace")


def assess(stock, causal, baseline, observed, model, plan_dir=None):
    traced = assess_branches(stock, causal, observed)
    if not all(row["stages_exact"] == old["stages_exact"]
               for row, old in zip(traced["comparisons"], baseline["comparisons"], strict=True)):
        raise ValueError("capture changed the MoE branch trace")
    capture = observed / "capture"
    receipts = []
    if plan_dir is not None:
        plan_dir.mkdir(mode=0o700, exist_ok=False)
    for rank in (0, 1):
        weight = checkpoint_weight(model, rank)
        weight_hash = digest(weight)
        words = weight.view(__import__("torch").uint16).numpy()
        records = [json.loads(line) for line in (capture / f"layer0-moe-rank-{rank}.jsonl").read_text().splitlines()]
        reference = solo_input = solo_output = None
        panels = []
        cells = []
        for case, (sequence, rows, offset) in enumerate(((100, 128, 0), (2, 256, 0), (5, 256, 128))):
            wave = select(records, rank, sequence, rows, offset)
            projection, = [row for row in wave if row["stage"] == "shared-gate_up_proj"]
            if projection["weight_sha256"] != weight_hash:
                raise ValueError(f"shared TP rank {rank} checkpoint slice differs from loaded weight")
            end = offset + 128
            lhs = matrix(capture, projection["operand"], rank, case, "input", rows, 2048)[offset:end]
            output = matrix(capture, projection["projection"], rank, case, "output", rows, 512)[offset:end]
            verify_focal(wave[0]["history"], lhs)
            verify_focal(projection["history"], output)
            if reference is None:
                solo_input, solo_output = lhs, output
                tiles = list(certified_tiles(lhs, words))
                reference = np.concatenate([tile for _, tile, _ in tiles])
                fallback = sum(count for _, _, count in tiles)
            elif not np.array_equal(lhs, solo_input):
                raise ValueError(f"shared projection input differs at rank {rank} offset {offset}")
            cells.append(dict(rows=rows, offset=offset, operand=projection["operand"]["sha256"],
                              projection=projection["projection"]["sha256"]))
            panels.append(dict(rows=rows, offset=offset,
                               stock_vs_solo_words=int(np.count_nonzero(output != solo_output)),
                               stock_vs_exact_words=int(np.count_nonzero(output != reference))))
        if plan_dir is not None:
            payload = reference.tobytes()
            plan = dict(rank=rank, source=observed.name, weight_sha256=weight_hash,
                        exact_sha256=sha256(payload).hexdigest(), cells=cells)
            for filename, blob in ((f"rank{rank}.raw", payload),
                                   (f"rank{rank}.json", json.dumps(plan).encode())):
                fd = os.open(plan_dir / filename, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "wb") as out:
                    out.write(blob)
        receipts.append(dict(rank=rank, weight_sha256=weight_hash, exact_words=reference.size,
                             integer_fallback_words=fallback, exact_sha256=sha256(reference.tobytes()).hexdigest(),
                             panels=panels))
    return dict(run=observed.name, frozen_wires_exact=True, identical_projection_inputs=True, ranks=receipts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stock", "causal", "baseline", "observed", "model"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--plan-dir", type=Path)
    args = parser.parse_args()
    proof = json.loads((args.baseline / "moe-assessment.json").read_text())
    if proof["run"] != args.baseline.name or proof["frozen_wires_exact"] is not True:
        raise ValueError("missing frozen branch control")
    print(json.dumps(assess(args.stock, args.causal, proof, args.observed, args.model, args.plan_dir), indent=2))
