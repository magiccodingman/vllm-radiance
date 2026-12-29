"""Generate opposite-sign rank-8 Q/V routing canaries from the pinned Muse INT4 config."""
import argparse
import hashlib
import json
import random
import struct
from pathlib import Path

from prepare import META


def write_pair(cfg, out):
    h = cfg["hidden_size"]
    heads = cfg["num_attention_heads"]
    kv = cfg["num_key_value_heads"]
    dim = cfg["head_dim"]
    layers = cfg["num_hidden_layers"]
    if (h, cfg["vocab_size"], layers) != (6656, 202048, 52) or not 0 < kv <= heads or dim <= 0:
        raise ValueError("wrong Muse geometry")
    modules = {"q_proj": heads * dim, "v_proj": kv * dim}
    config = dict(peft_type="LORA", r=8, lora_alpha=16, bias="none", inference_mode=True,
                  target_modules=list(modules), task_type="CAUSAL_LM",
                  base_model_name_or_path="meta-models/Muse-Glimmer-1.5-30B-INT4")
    out.mkdir()
    for name, sign in [("plus", 1), ("minus", -1)]:
        rng = random.Random(213)
        header, buf = {}, bytearray()
        for layer in (0, layers - 1):
            for leaf, n in modules.items():
                path = f"base_model.model.model.language_model.layers.{layer}.self_attn.{leaf}"
                for ab, shape in (("A", [8, h]), ("B", [n, 8])):
                    start = len(buf)
                    for _ in range(shape[0] * shape[1]):
                        value = rng.choice((-1, 1)) * (sign if ab == "B" else 1) / 64
                        buf.extend(struct.pack("<f", value)[2:])
                    header[f"{path}.lora_{ab}.weight"] = dict(
                        dtype="BF16", shape=shape, data_offsets=[start, len(buf)])
        raw = json.dumps(header).encode()
        raw += b" " * (-len(raw) % 8)
        card = out / name
        card.mkdir()
        (card / "adapter_config.json").write_text(json.dumps(config, indent=2))
        (card / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + buf)


def from_source(path, out):
    pin, = [p for p in json.loads((META / "pins.json").read_text())
            if p["id"].endswith("-INT4")]
    item, = [f for f in pin["siblings"] if f["rfilename"] == "config.json"]
    data = path.read_bytes()
    if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != item["blobId"]:
        raise ValueError("expected original INT4 config from " + pin["sha"])
    write_pair(json.loads(data)["text_config"], out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    from_source(args.config, args.output)
