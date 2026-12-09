"""Replay checkpoint-bound QKVZ with the original native packed inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

import torch

from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection


PACKED = {2718: 1294, 2725: 1301}
PANELS = {0: (107, 108, 109, 236), 1: (108, 109, 111, 237)}
PREFIX = "model.language_model.layers.{layer}.linear_attn."
SECTIONS = (
    ("in_proj_qkv", 0, 2048),
    ("in_proj_qkv", 2048, 2048),
    ("in_proj_qkv", 4096, 4096),
    ("in_proj_z", 0, 4096),
)


def sha(value):
    return hashlib.sha256(value.detach().contiguous().view(torch.uint8).numpy()).hexdigest()


def checkpoint_weight(checkpoint, rank, layer):
    index = json.loads((checkpoint / "model.safetensors.index.json").read_bytes())["weight_map"]
    rows = []
    for tensor, start, width in SECTIONS:
        key = PREFIX.format(layer=layer) + tensor + ".weight"
        with (checkpoint / index[key]).open("rb") as stream:
            header_length, = struct.unpack("<Q", stream.read(8))
            if header_length > 32 * 1024**2:
                raise ValueError("checkpoint header exceeds reader cap")
            header = json.loads(stream.read(header_length))[key]
            if header["dtype"] != "BF16" or header["shape"][1] != 2048:
                raise ValueError("unexpected checkpoint projection descriptor")
            offset = (start + rank * width // 2) * 4096
            stream.seek(8 + header_length + header["data_offsets"][0] + offset)
            payload = bytearray(stream.read(width // 2 * 4096))
        if len(payload) != width // 2 * 4096:
            raise ValueError("truncated projection shard")
        rows.append(torch.frombuffer(payload, dtype=torch.bfloat16).reshape(-1, 2048))
    return torch.cat(rows)


def differing(left, right):
    return int(torch.count_nonzero(left.view(torch.uint16) != right.view(torch.uint16)))


def replay(checkpoint, captures, rank, profile, layer, native):
    weight_cpu = checkpoint_weight(checkpoint, rank, layer)
    receipts = [json.loads(line) for line in (captures / f"qkvz-layer{layer}-rank{rank}.jsonl").read_text().splitlines()]
    if [row["packed"] for row in receipts] != list(PACKED):
        raise ValueError("missing QKVZ placement receipts")
    frames = {}
    for row in receipts:
        m = row["packed"]
        if row["rank"] != rank or sha(weight_cpu) != row["weight_sha256"]:
            raise ValueError("QKVZ weight or rank does not match live receipt")
        frame = torch.load(captures / f"qkvz-private-rank{rank}-m{m}.pt", map_location="cpu", weights_only=True)
        packed, stock = frame["packed_input"], frame["focal_stock"]
        if (packed.shape != (m, 2048) or stock.shape != (1424, 6144)
                or sha(packed[PACKED[m]:]) != row["logical_input_sha256"]
                or any(t.dtype != torch.bfloat16 for t in (packed, stock))):
            raise ValueError("invalid private projection capture")
        parts={name:[sha(piece) for piece in stock[:,lo:hi]]
               for name,lo,hi in (("qkv",0,4096),("z",4096,6144))}
        if parts!=row["parts"]:
            raise ValueError("full focal output does not match retained proof")
        frames[m] = packed,stock,row
    m0,m1=PACKED
    a,b=(frame[1] for frame in frames.values())
    differing_rows=torch.any(a.view(torch.int16)!=b.view(torch.int16),dim=1).nonzero().flatten().tolist()
    if layer==2:
        panels=list(PANELS[rank])
    else:
        stable=set(range(len(a)))-set(differing_rows)
        panels=sorted(set(differing_rows)|{min(stable),max(stable)})
    if len(panels)>128:
        raise ValueError("affected row panel exceeds this diagnostic limit")
    selected=[packed[[PACKED[m]+i for i in panels]] for m,(packed,_,_) in frames.items()]
    if differing(*selected):
        raise ValueError("paired focal operands are unequal")
    oracle, _ = certify_tiled_fp64_bf16_projection(selected[0],weight_cpu)
    cells={}
    for m,(packed,stock,row) in frames.items():
        stats={"reference_vs_native":differing(oracle,stock[panels])}
        if native:
            from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

            torch.cuda.set_device(rank)
            stride = tuple(row["descriptor"]["weight_stride"])
            weight = torch.empty_strided(weight_cpu.shape, stride, device="cuda", dtype=weight_cpu.dtype)
            weight.copy_(weight_cpu)
            gpu_input = packed.cuda()
            actual = rocm_unquantized_gemm_impl(gpu_input, weight, None)[PACKED[m]:].cpu()
            stats["packed_differing_words"]=differing(actual,stock)
            if stats["packed_differing_words"]:
                raise ValueError(f"native replay failed for rank {rank} M{m}: {stats}")
            single=torch.cat([rocm_unquantized_gemm_impl(x.cuda(), weight, None).cpu()
                              for x in selected[0].split(1)])
            stats["m1_vs_reference"]=differing(single,oracle)
            if profile and rank==0:
                torch.cuda.synchronize()
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                       torch.profiler.ProfilerActivity.CUDA]) as trace:
                    traced=rocm_unquantized_gemm_impl(gpu_input,weight,None)
                    torch.cuda.synchronize()
                if differing(traced[PACKED[m]:].cpu(),actual):
                    raise ValueError("profiling changed native replay")
                stats["observed_device_kernels"]=sorted({event.name for event in trace.events()
                                                         if event.device_type==torch.autograd.DeviceType.CUDA})
        cells[m]=stats
    return dict(layer=layer,rank=rank,weight_sha256=sha(weight_cpu),
                stock_differing_rows=differing_rows,reference_panel_offsets=panels,cells=cells)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("captures", type=Path)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--layer", type=int, choices=(2,4), default=2)
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    result = {rank: replay(args.checkpoint, args.captures, rank, args.profile, args.layer, args.native) for rank in (0, 1)}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
