"""Authenticate packed layer-three QKV inputs and replay the native projection."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import torch



PACKED = {2718: 1294, 2725: 1301}
PREFIX = "model.language_model.layers.{layer}.self_attn."


def digest(value):
    return hashlib.sha256(value.detach().contiguous().view(torch.uint8).numpy()).hexdigest()


def checkpoint_qkv(checkpoint, rank, *, layer=3):
    if layer not in (3, 7, 11, 15, 19, 23, 27, 31, 35, 39):
        raise ValueError("unsupported QSA replay descriptor layer")
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    sections = []
    for name, count in (("q_proj", 8192), ("k_proj", 512), ("v_proj", 512)):
        name = PREFIX.format(layer=layer) + name + ".weight"
        with (checkpoint / index[name]).open("rb") as stream:
            size, = struct.unpack("<Q", stream.read(8))
            if size > 32 * 1024**2:
                raise ValueError("checkpoint header exceeds reader cap")
            info = json.loads(stream.read(size))[name]
            offsets = info["data_offsets"]
            if info["dtype"] != "BF16" or info["shape"] != [count, 2048] or offsets[1] - offsets[0] != count * 4096:
                raise ValueError(f"unexpected source descriptor for {name}")
            stream.seek(8 + size + offsets[0] + rank * (count // 2) * 4096)
            raw = bytearray(stream.read((count // 2) * 4096))
        if len(raw) != (count // 2) * 4096:
            raise ValueError(f"truncated source weights for {name}")
        sections.append(torch.frombuffer(raw, dtype=torch.bfloat16).reshape(-1, 2048))
    return torch.cat(sections)


def differing(left, right):
    return int(torch.count_nonzero(left.view(torch.int16) != right.view(torch.int16)))


def load_frame(captures, rank, packed, digest_rows, weight):
    path = captures / f"layer3-qkv-rank{rank}-m{packed}.pt"
    frame = torch.load(path, map_location="cpu", weights_only=True)
    meta = json.loads((captures / f"layer3-weight-rank{rank}-m{packed}.json").read_text())["qkv"]
    first = PACKED[packed]
    stock = frame["result"]
    offsets = list(frame["offsets"])
    if (frame["first"] != first or tuple(frame["activation"].shape) != (packed, 2048)
            or frame["activation"].dtype != torch.bfloat16 or stock.dtype != torch.bfloat16
            or tuple(stock.shape) != (len(offsets), 4608)
            or digest(weight) != meta["sha256"] or meta["shape"] != [4608, 2048]
            or meta["method"] != "UnquantizedLinearMethod"):
        raise ValueError(f"live descriptor or weight differs for rank {rank} M{packed}")
    span, trace = digest_rows
    if [digest(row) for row in frame["activation"][first:]] != span["spans"]["3:attention-input"]:
        raise ValueError("packed input does not bind all focal rows")
    if offsets != trace["offsets"] or [digest(row) for row in stock] != trace["stages"]["qkv"]["rows"]:
        raise ValueError("raw result does not bind the focal QKV witness")
    return frame, meta


def analyze(checkpoint, captures, rank, native):
    from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection

    weight = checkpoint_qkv(checkpoint, rank)
    source = [captures / f"{name}-rank{rank}.jsonl" for name in ("producer-spans", "qsa3-attention")]
    records = [[json.loads(line) for line in path.read_text().splitlines()] for path in source]
    if any(tuple(row["packed"] for row in rows) != tuple(PACKED)
           or any(row["rank"] != rank for row in rows) for rows in records):
        raise ValueError("placement receipt does not bind both rank-local inputs")
    lanes = {m: load_frame(captures, rank, m, rows, weight)
             for m, rows in zip(PACKED, zip(*records, strict=True), strict=True)}
    a, b = (frame for frame, _ in lanes.values())
    if a["offsets"] != b["offsets"]:
        raise ValueError("paired offsets differ")
    selected = [position for position, (left, right) in enumerate(zip(a["result"], b["result"], strict=True))
                if differing(left, right)]
    positions = sorted(set(selected + [0, len(a["offsets"]) - 1]))
    common = [frame["activation"][[PACKED[m] + frame["offsets"][i] for i in positions]]
              for m, (frame, _) in lanes.items()]
    if differing(*common):
        raise ValueError("selected operands differ by placement")
    oracle, certificate = certify_tiled_fp64_bf16_projection(common[0], weight)
    result = {"rank": rank, "descriptor": lanes[2718][1],
              "screened_offsets": [a["offsets"][i] for i in positions],
              "stock_cross_placement_different_words": differing(a["result"], b["result"]),
              "reference_vs_stock": {m: differing(oracle, frame["result"][positions])
                                     for m, (frame, _) in lanes.items()}}
    result["native"] = None
    if native:
        torch.cuda.set_device(rank)
        from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

        result["native"] = {}
        singles = []
        for m, (frame, desc) in lanes.items():
            gpu_weight = torch.empty_strided(weight.shape, tuple(desc["strides"]), dtype=weight.dtype, device="cuda")
            gpu_weight.copy_(weight)
            inputs = frame["activation"].cuda()
            rows = [PACKED[m] + i for i in frame["offsets"]]
            values = rocm_unquantized_gemm_impl(inputs, gpu_weight, None)[rows].cpu()
            native_differences = differing(values, frame["result"])
            if native_differences:
                raise ValueError(f"native replay failed at rank {rank} M{m}: {native_differences} words")
            one = torch.cat([rocm_unquantized_gemm_impl(inputs[i:i+1], gpu_weight, None).cpu()
                             for i in (rows[pos] for pos in positions)])
            singles.append(one)
            result["native"][m] = {"packed_replay_different_words": native_differences,
                                   "m1_vs_reference": differing(one, oracle),
                                   "m1_vs_stock": differing(one, frame["result"][positions])}
        result["m1_cross_placement_different_words"] = differing(*singles)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("captures", type=Path)
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    print(json.dumps([analyze(args.checkpoint, args.captures, rank, args.native)
                      for rank in (0, 1)], indent=2))


if __name__ == "__main__":
    main()
