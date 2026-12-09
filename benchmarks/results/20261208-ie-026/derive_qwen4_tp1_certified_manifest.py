"""Reconstruct packed BF16 projection identities and verify both frozen TP2 shards."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


ROW_BYTES = 2048 * 2
SITES = {
    "main_qkv": ("3.self_attn", (("q_proj", (8192,)), ("k_proj", (512,)), ("v_proj", (512,)))),
    "gdn_qkvz": ("4.linear_attn", (("in_proj_qkv", (2048, 2048, 4096)), ("in_proj_z", (4096,)))),
}


def component(model, weight_map, name, spans, digests):
    with (model / weight_map[name]).open("rb") as shard:
        size = int.from_bytes(shard.read(8), "little")
        if not 0 < size <= 128 * 1024**2:
            raise ValueError("Invalid safetensors header allocation")
        field = json.loads(shard.read(size))[name]
        start, stop = field["data_offsets"]
        if (field["dtype"] != "BF16" or field["shape"] != [sum(spans), 2048]
                or start < 0 or stop - start != sum(spans) * ROW_BYTES):
            raise ValueError(f"Unexpected packed weight descriptor: {name}")
        shard.seek(8 + size + start)
        for span in spans:
            for rank in (0, 1):
                count = span // 2 * ROW_BYTES
                payload = shard.read(count)
                if len(payload) != count:
                    raise ValueError(f"Truncated packed weight segment: {name}")
                digests["tp1"].update(payload)
                digests[str(rank)].update(payload)


def derive(model, frozen):
    index = (model / "model.safetensors.index.json").read_bytes()
    weight_map = json.loads(index)["weight_map"]
    manifest = {"0": {}}
    verified = {"0": {}, "1": {}}
    for site, (layer, components) in SITES.items():
        digests = {key: sha256() for key in ("0", "1", "tp1")}
        for name, spans in components:
            component(model, weight_map, f"model.language_model.layers.{layer}.{name}.weight",
                      spans, digests)
        for rank in ("0", "1"):
            actual = digests[rank].hexdigest()
            if actual != frozen[rank][site]:
                raise ValueError(f"Packed weight differs from frozen TP2 rank {rank}: {site}")
            verified[rank][site] = actual
        manifest["0"][site] = digests["tp1"].hexdigest()
    return dict(index_sha256=sha256(index).hexdigest(), frozen_tp2_verified=verified,
                tp1_manifest=manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("frozen_tp2", type=Path)
    args = parser.parse_args()
    print(json.dumps(derive(args.model, json.loads(args.frozen_tp2.read_text())), indent=2))
