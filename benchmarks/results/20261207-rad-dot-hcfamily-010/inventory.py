"""Inventory checkpoint HC descriptors from safetensors headers only."""
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import re
import sys


@lru_cache
def header(path):
    with path.open("rb") as f:
        count = int.from_bytes(f.read(8), "little")
        if not 0 < count <= 100_000_000:
            raise ValueError("invalid checkpoint header span")
        return json.loads(f.read(count))


def inventory(model):
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    groups = defaultdict(list)
    pattern = re.compile(
        r"model.language_model.layers.(\d+).(attn|mlp)_hyper_connection.input_mix_weight_down.weight"
    )
    for key, name in index.items():
        match = pattern.fullmatch(key)
        if match is None:
            continue
        inject = key.replace("input_mix_weight_down", "block_inject_weight")
        weights = [header(model / index[k])[k] for k in (key, inject)]
        descriptor = tuple((v["dtype"], tuple(v["shape"])) for v in weights)
        groups[(match[2], descriptor)].append(int(match[1]))
    return [{"family": family, "down": descriptor[0], "inject": descriptor[1],
             "layers": sorted(layers)}
            for (family, descriptor), layers in sorted(groups.items())]


if __name__ == "__main__":
    print(json.dumps(inventory(Path(sys.argv[1])), indent=2))
