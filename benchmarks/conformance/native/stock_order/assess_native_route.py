"""Compare actual routes and distinct checkpoint-derived FP64 accuracy references."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from assess_moe_site import bf16, compare, load

from qwen_r9700_lab.conformance_reference import unpack_mxfp4

PREFIX = "model.language_model.layers.7.mlp.experts"


def decode(weight, scale):
    return unpack_mxfp4(weight, scale, dtype=np.float64)


def read_packed(model, index, key):
    shard = model / index[key]
    with shard.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        metadata = json.loads(stream.read(size))[key]
    if metadata["dtype"] != "U8":
        raise ValueError(f"expected original uint8 data for {key}")
    return np.memmap(shard, mode="r", dtype="u1", shape=tuple(metadata["shape"]),
                     offset=8 + size + metadata["data_offsets"][0])


def reference(model, index, values, rank):
    x = bf16(values["x"]).astype(np.float64)
    weight_values = values["gammas"]
    if weight_values.dtype == np.dtype("<u2"):
        weight_values = bf16(weight_values)
    reference = np.zeros_like(x)
    hashes = {}
    for expert, probability in zip(values["ids"], weight_values, strict=True):
        matrices, digests = [], {}
        for projection in ("gate_proj", "up_proj", "down_proj"):
            key = f"{PREFIX}.{int(expert)}.{projection}"
            weight, scale = [read_packed(model, index, f"{key}.{field}")
                             for field in ("weight", "weight_scale")]
            first, last = rank * 256, (rank + 1) * 256
            if projection == "down_proj":
                weight, scale = weight[:, first//2:last//2], scale[:, first//32:last//32]
            else:
                weight, scale = weight[first:last], scale[first:last]
            matrices.append(decode(weight, scale))
            digests[projection] = sha256(scale.tobytes()).hexdigest()
        gate, up, down = matrices
        g = gate @ x
        intermediate = (g / (1 + np.exp(-g))) * (up @ x)
        reference += (down @ intermediate) * float(probability)
        hashes[int(expert)] = digests
    return reference, hashes


def assess(run, prior, model):
    from assess_moe_boundary_probe import read

    target = run / "target"
    if read(target) != read(prior / "target"):
        raise ValueError("native route observer altered the frozen inference witness")
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    reports = {}
    for rank in range(2):
        a, b = [load(target / "captures", arm + "-family-trace", rank, "native-route")
                for arm in ("solo", "mixed")]
        ma, solo = a
        mb, mixed = b
        if ma["applies_weights_on_input"] or mb["applies_weights_on_input"]:
            raise ValueError("reference only covers weights on expert output")
        changes = {name: compare(solo[name], mixed[name]) for name in ("x", "ids", "gammas", "output")}
        expected, hashes = reference(model, index, solo, rank)
        accuracy = {}
        for arm, values in (("solo", solo), ("mixed", mixed)):
            value = bf16(values["output"]).astype(np.float64)
            accuracy[arm] = float(np.linalg.norm(value - expected) / np.linalg.norm(expected))
        reports[rank] = dict(
            parity=changes, actual_expert_ids=solo["ids"].tolist(),
            observed_local_routes={arm: [int(v["hist"][expert]) for expert in solo["ids"]]
                                  for arm, v in (("solo", solo), ("mixed", mixed))},
            checkpoint_scale_sha256=hashes, fp64_relative_l2=accuracy,
            live_packing_same=ma["packing"] == mb["packing"], receipts=[ma, mb])
    return dict(observer_fidelity=True, ranks=reports)


if __name__ == "__main__":
    print(json.dumps(assess(*map(Path, sys.argv[1:])), indent=2))
