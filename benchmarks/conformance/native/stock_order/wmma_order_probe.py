"""Probe the observable 64-wide K rotations implied by library StaggerU."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl

from gdn_wmma_feasibility import KEY, digest


@triton.jit
def projection(x, weight, output, offset, swap: tl.constexpr):
    columns = tl.program_id(0) * 16 + tl.arange(0, 16)
    rows = tl.arange(0, 16)
    inner = tl.arange(0, 16)
    accumulator = tl.full((16, 16), 0, tl.float32)
    for tile in range(128):
        k = ((tile + 4 * offset) % 128) * 16 + inner
        if swap:
            w = tl.load(weight + columns[:, None] * 2048 + k[None, :])
            a = tl.load(x + k[:, None] + tl.full((16, 16), 0, tl.int32))
            accumulator = tl.dot(w, a, accumulator)
        else:
            a = tl.load(x + k[None, :] + tl.full((16, 16), 0, tl.int32))
            w = tl.load(weight + columns[None, :] * 2048 + k[:, None])
            accumulator = tl.dot(a, w, accumulator)
    if swap:
        tl.store(output + columns[:, None] + tl.full((16, 16), 0, tl.int32),
                 accumulator, rows[None, :] == 0)
    else:
        tl.store(output + columns[None, :] + tl.full((16, 16), 0, tl.int32),
                 accumulator, rows[:, None] == 0)


def load_checkpoint(model):
    index = json.loads((model / "model.safetensors.index.json").read_text())
    shard = model / index["weight_map"][KEY]
    with shard.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        info = json.loads(f.read(size))[KEY]
    if info["dtype"] != "BF16" or info["shape"] != [2048, 4096]:
        raise ValueError("unexpected weight descriptor")
    return np.memmap(shard, mode="r", dtype="<i2", shape=(2048, 4096),
                     offset=8 + size + info["data_offsets"][0])


def replay(model, captures):
    weights = load_checkpoint(model)
    results = {}
    for rank, witness in enumerate((1833, 824)):
        device = torch.device("cuda", rank)
        torch.cuda.set_device(device)
        if torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx1201":
            raise ValueError("expected both physical gfx1201 GPUs")
        stem = captures / "layer5-solo-candidate0-trace-projection-"
        def row(kind):
            path = stem.with_name(stem.name + f"{kind}-{rank}.bin")
            return torch.from_numpy(np.fromfile(path, dtype="<i2")).view(torch.bfloat16).to(device)
        x, stock = row("input"), row("local")
        weight = torch.from_numpy(weights[:, rank*2048:(rank+1)*2048].copy()).view(torch.bfloat16).to(device)
        if digest(torch.nn.functional.linear(x[None], weight)[0]) != digest(stock):
            raise ValueError("library M1 did not reproduce frozen oracle")
        observed = {}
        for swap in (False, True):
            flags, wrong, witnesses = [], [], []
            for k in range(32):
                out = torch.empty_like(stock)
                # Use a runtime offset so this experiment compiles only twice per architecture.
                compiled = projection[(128,)](x, weight, out, k, swap, num_warps=4)
                bad = out.view(torch.int16) != stock.view(torch.int16)
                flags.append((~bad).reshape(32, 64).all(dim=1).cpu().tolist())
                wrong.append(int(bad.sum()))
                witnesses.append(f"{int(out.view(torch.int16)[witness]) & 0xffff:04x}")
                if "v_wmma" not in compiled.asm.get("amdgcn", ""):
                    raise ValueError("probe did not emit WMMA")
            observed[str(swap)] = dict(failing_elements=wrong, matching_tiles=flags,
                                       witness_bits=witnesses)
        results[rank] = dict(witness=witness, stock=f"{int(stock.view(torch.int16)[witness]) & 0xffff:04x}",
                             activation=digest(x), weight=digest(weight), modes=observed)
    return results


if __name__ == "__main__":
    print(json.dumps(replay(*map(Path, sys.argv[1:])), indent=2))
