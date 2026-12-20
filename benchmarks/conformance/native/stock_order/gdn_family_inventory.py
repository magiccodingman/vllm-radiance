"""Enumerate GDN projection layout and checkpoint rank fingerprints."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def inventory(model):
    config = json.loads((model / "config.json").read_text())["text_config"]
    filenames = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    shards = {}
    sites = {}
    for layer, kind in enumerate(config["layer_types"]):
        if kind != "linear_attention":
            continue
        key = f"model.language_model.layers.{layer}.linear_attn.out_proj.weight"
        filename = filenames[key]
        if filename not in shards:
            with (model / filename).open("rb") as stream:
                length = int.from_bytes(stream.read(8), "little")
                shards[filename] = (8 + length, json.loads(stream.read(length)))
        offset, header = shards[filename]
        tensor = header[key]
        shape = tensor["shape"]
        entry = dict(checkpoint_key=key, shard=filename, dtype=tensor["dtype"], shape=shape)
        if tensor["dtype"] == "BF16" and shape == [2048, 4096]:
            values = np.memmap(model / filename, mode="r", dtype="<u2", shape=tuple(shape),
                               offset=offset + tensor["data_offsets"][0])
            entry["rank_sha256"] = [sha256(values[:, r*2048:(r+1)*2048].tobytes()).hexdigest()
                                    for r in range(2)]
        sites[layer] = entry
    return dict(excluded_architecture=[i for i, kind in enumerate(config["layer_types"])
                                       if kind != "linear_attention"], sites=sites)


def packed_inventory(model):
    config = json.loads((model / "config.json").read_text())["text_config"]
    filenames = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    shards = {}
    family = {}
    for layer, kind in enumerate(config["layer_types"]):
        if kind != "linear_attention":
            continue
        tensors = {}
        for projection in ("in_proj_qkv", "in_proj_z"):
            key = f"model.language_model.layers.{layer}.linear_attn.{projection}.weight"
            shard = filenames[key]
            if shard not in shards:
                with (model / shard).open("rb") as stream:
                    length = int.from_bytes(stream.read(8), "little")
                    if not 0 < length <= 32 * 1024**2:
                        raise ValueError("unexpected safetensors header size")
                    shards[shard] = json.loads(stream.read(length))
            header = shards[shard][key]
            tensors[projection] = (header["dtype"], *header["shape"])
        qkv = tensors["in_proj_qkv"]
        z = tensors["in_proj_z"]
        descriptor = f"qkv={qkv[0]}:{qkv[1]}x{qkv[2]};z={z[0]}:{z[1]}x{z[2]}"
        family.setdefault(descriptor, []).append(layer)
    return {"checkpoint": model.name, "projection_families": family,
            "excluded_non_gdn": [i for i, kind in enumerate(config["layer_types"])
                                 if kind != "linear_attention"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--packed-qkvz", action="store_true")
    args = parser.parse_args()
    collect = packed_inventory if args.packed_qkvz else inventory
    print(json.dumps(collect(args.checkpoint), indent=2))
