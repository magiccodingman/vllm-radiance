"""Enumerate GDN projection layout and checkpoint rank fingerprints."""
from hashlib import sha256
import json
from pathlib import Path
import sys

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


if __name__ == "__main__":
    print(json.dumps(inventory(Path(sys.argv[1])), indent=2))
