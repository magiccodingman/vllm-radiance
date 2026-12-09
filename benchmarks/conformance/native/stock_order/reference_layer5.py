"""Compute a small FP64 reference from the original BF16 checkpoint."""
import json
from pathlib import Path
import sys

import numpy as np

KEY = "model.language_model.layers.5.linear_attn.out_proj.weight"


def bf16(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def projection_weights(model, *, key=KEY):
    index = json.loads((model / "model.safetensors.index.json").read_text())
    shard = model / index["weight_map"][key]
    with shard.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
    item = header[key]
    out, width = item["shape"]
    if item["dtype"] != "BF16" or width % 2:
        raise ValueError("expected original BF16 projection with a two-way input split")
    data = np.memmap(shard, dtype="<u2", mode="r", shape=(out, width),
                     offset=8 + size + item["data_offsets"][0])
    return shard, data


def reference(model, captures, report, rank):
    shard, data = projection_weights(model)
    out, width = data.shape
    solo = np.fromfile(captures / f"layer5-solo-candidate0-trace-projection-input-{rank}.bin", dtype="<u2")
    mixed = np.fromfile(captures / f"layer5-mixed-candidate0-trace-projection-input-{rank}.bin", dtype="<u2")
    if not np.array_equal(solo, mixed) or len(solo) != width // 2:
        raise ValueError("checkpoint-backed reference needs one identical TP-local input row")
    diffs = report["projection"][str(rank)]["projection-local"]["diff"]
    indices = sorted({0, out // 2, out - 1} | {x[0] for x in diffs["first_indices_and_bits"]})
    actual = [np.fromfile(captures / f"layer5-{lane}-candidate0-trace-projection-local-{rank}.bin",
                          dtype="<u2") for lane in ("solo", "mixed")]
    if any(len(x) != out for x in actual):
        raise ValueError("TP-local projection output shape disagrees with checkpoint")
    values = []
    for i in indices:
        fp64 = float(bf16(data[i, rank * len(solo):(rank + 1) * len(solo)]).astype(np.float64)
                     @ bf16(solo).astype(np.float64))
        values.append({"index": i, "fp64": fp64, "stock_solo": float(bf16(actual[0][i:i+1])[0]),
                       "stock_mixed": float(bf16(actual[1][i:i+1])[0])})
    return {"checkpoint_key": KEY, "shard": shard.name, "shape": [out, width], "rows": values}


def check_reduction(captures):
    comparisons = {}
    for lane in ("solo", "mixed"):
        def read(stage, rank):
            path = captures / f"layer5-{lane}-candidate0-trace-{stage}-{rank}.bin"
            return np.fromfile(path, dtype="<u2")

        summed = bf16(read("projection-local", 0)) + bf16(read("projection-local", 1))
        bits = summed.view(np.uint32)
        expected = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
        comparisons[lane] = [int(np.count_nonzero(expected != read("projection-return", rank)))
                             for rank in range(2)]
    return comparisons


def full_rank_local_arithmetic(model, captures):
    """Adjudicate the saved identical-input GDN stock conflict against FP64."""
    from hashlib import sha256

    import torch

    from qwen_r9700_lab.linear_policy_evidence import exact_dot_rounds_to_bf16, fp64_bf16_reference

    shard, data = projection_weights(model)
    out, width = data.shape
    if (out, width) != (2048, 4096):
        raise ValueError("unexpected GDN TP2 checkpoint shape")

    def load(lane, stage, rank):
        source = captures / f"layer5-{lane}-candidate0-trace-projection-{stage}-{rank}.bin"
        return torch.from_numpy(np.fromfile(source, dtype="<i2")).view(torch.bfloat16)

    reports = []
    for rank in (0, 1):
        solo, mixed = (load(lane, "input", rank) for lane in ("solo", "mixed"))
        if solo.numel() != width // 2 or not torch.equal(solo.view(torch.int16), mixed.view(torch.int16)):
            raise ValueError("GDN replay operands differ across geometry")
        stock_solo, stock_mixed = (load(lane, "local", rank) for lane in ("solo", "mixed"))
        weights = np.ascontiguousarray(data[:, rank * len(solo):(rank + 1) * len(solo)])
        weight = torch.from_numpy(weights.view(np.int16)).view(torch.bfloat16)
        previous = fp64_bf16_reference(solo, weight)
        reference = fp64_bf16_reference(solo, weight, direct=True)
        solo_bits = stock_solo.view(torch.int16)
        mixed_bits = stock_mixed.view(torch.int16)
        references = reference.view(torch.int16)
        dispute = torch.where(solo_bits != mixed_bits)[0].tolist()
        reports.append(dict(
            rank=rank, position_source="sealed stock pair",
            input_sha256=sha256(solo.view(torch.uint8).numpy().tobytes()).hexdigest(),
            weight_sha256=sha256(weights.tobytes()).hexdigest(),
            direct_rounding_differences=int((previous.view(torch.int16) != references).sum()),
            stock_solo_differences=int((solo_bits != references).sum()),
            stock_mixed_differences=int((mixed_bits != references).sum()),
            adjudication=[dict(
                output=i, solo_exact=exact_dot_rounds_to_bf16(solo, weight[i], stock_solo[i]),
                mixed_exact=exact_dot_rounds_to_bf16(solo, weight[i], stock_mixed[i]),
                fp64_exact=exact_dot_rounds_to_bf16(solo, weight[i], reference[i]),
            ) for i in dispute],
        ))
    return dict(checkpoint_key=KEY, shard=shard.name, authentic_tp2_operands=True,
                reports=reports, stock_reduction_check=check_reduction(captures))


if __name__ == "__main__":
    model, captures, receipt = map(Path, sys.argv[1:])
    report = json.loads(receipt.read_text())
    values = {str(rank): reference(model, captures, report, rank) for rank in range(2)}
    values["post_collective_disagreements_with_bf16_rounded_sum"] = check_reduction(captures)
    print(json.dumps(values, indent=2))
