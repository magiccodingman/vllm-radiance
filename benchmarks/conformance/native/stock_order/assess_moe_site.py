"""Compare exact MoE operands and outputs with quiet, hashed receipts."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np



def unpack(raw, dtype):
    types = {"torch.bfloat16": "<u2", "torch.float32": "<f4",
             "torch.int32": "<i4", "torch.int64": "<i8", "torch.int16": "<i2",
             "torch.float16": "<f2", "torch.uint16": "<u2", "torch.uint32": "<u4"}
    if dtype not in types:
        raise ValueError(f"unhandled operand dtype {dtype}")
    return np.frombuffer(raw, dtype=types[dtype])


def load(root, arm, rank, kind):
    prefix = root / f"ie022-{arm}-{rank}-{kind}"
    report = json.loads(prefix.with_suffix(".json").read_text())
    result = {}
    for name, meta in report["tensors"].items():
        raw = prefix.with_name(prefix.name + f"-{name}.bin").read_bytes()
        if sha256(raw).hexdigest() != meta["sha256"]:
            raise ValueError("MoE operand receipt hash mismatch")
        result[name] = unpack(raw, meta["dtype"]).reshape(meta["shape"])
    return report, result


def bf16(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def checkpoint_tensor(model, index, key):
    path = model / index[key]
    with path.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        tensor = json.loads(stream.read(size))[key]
    if tensor["dtype"] != "BF16":
        raise ValueError("stock shared checkpoint is not BF16")
    return np.memmap(path, mode="r", dtype="<u2", shape=tuple(tensor["shape"]),
                     offset=8 + size + tensor["data_offsets"][0])


def compare(left, right):
    if left.shape != right.shape or left.dtype != right.dtype:
        raise ValueError("incompatible focal tensors")
    unit = np.dtype(f"V{left.itemsize}")
    mismatch = np.flatnonzero(left.reshape(-1).view(unit) != right.reshape(-1).view(unit))
    return dict(elements=left.size, differing=len(mismatch), first_indices=mismatch[:16].tolist())


def assess(run, prior, model, shared_only=False):
    from assess_moe_boundary_probe import read

    target = run / "target"
    if read(target) != read(prior / "target"):
        raise ValueError("observer changed frozen Timestamp or Key")
    captures = target / "captures"
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    weights = [checkpoint_tensor(model, index,
               "model.language_model.layers.7.mlp.shared_expert." + suffix + "_proj.weight")
               for suffix in ("gate", "up")]
    results = {}
    for rank in range(2):
        paired = {}
        for kind in (("shared",) if shared_only else ("shared", "routed")):
            arms = [load(captures, arm + "-family-trace", rank, kind) for arm in ("solo", "mixed")]
            (m1, a), (mixed, b) = arms
            rows = (m1["row"], mixed["row"])
            names = ("input", "output") if kind == "shared" else ("input", "ids", "routing", "output")
            receipt = {key: compare(a[key][rows[0]], b[key][rows[1]]) for key in names}
            if kind == "shared":
                ranges = m1["output_partition"]
                if ranges != mixed["output_partition"] or len(ranges) != 2:
                    raise ValueError("unexpected packed projection partition")
                checkpoint = np.concatenate([
                    tensor[rank * width:(rank + 1) * width] if width * 2 == len(tensor) else tensor
                    for tensor, width in zip(weights, ranges, strict=True)])
                if checkpoint.shape != a["weight"].shape or not np.array_equal(checkpoint, a["weight"]):
                    raise ValueError("loaded packed matrix differs from checkpoint rank slice")
                if not np.array_equal(a["weight"], b["weight"]):
                    raise ValueError("packed weight changed across arms")
                if any(compare(arm["oracle"][0], a["output"][rows[0]])["differing"]
                       for arm in (a, b)):
                    raise ValueError("direct M1 oracle disagrees with frozen solo")
                indices = sorted(set(receipt["output"]["first_indices"]) | {0, 16})
                receipt["fp64_reference"] = [
                    dict(index=i, reference=float(bf16(checkpoint[i]).astype(np.float64)
                         @ bf16(a["input"][rows[0]]).astype(np.float64)),
                         stock_solo=int(a["output"][rows[0], i]), stock_mixed=int(b["output"][rows[1], i]))
                    for i in indices]
                receipt["checkpoint_exact"] = True
            else:
                receipt["focal_ids"] = a["ids"][rows[0]].tolist()
                receipt["focal_routing"] = a["routing"][rows[0]].tolist()
            receipt["receipts"] = [m1, mixed]
            paired[kind] = receipt
        results[rank] = paired
    return {"observer_fidelity": True, "ranks": results}


if __name__ == "__main__":
    print(json.dumps(assess(*map(Path, sys.argv[1:4]), shared_only="--shared-only" in sys.argv[4:]), indent=2))
