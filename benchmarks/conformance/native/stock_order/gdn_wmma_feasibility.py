"""Screen a tiled WMMA candidate against the pinned GDN focal row."""
import json
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch
import triton
import triton.language as tl

from reference_layer5 import KEY


@triton.jit
def project(x, w, y, rows: tl.constexpr, bk: tl.constexpr):
    m = tl.program_id(0) * 16 + tl.arange(0, 16)
    n = tl.program_id(1) * 16 + tl.arange(0, 16)
    k = tl.arange(0, bk)
    acc = tl.full((16, 16), 0., tl.float32)
    for start in range(2048 // bk):
        kk = k + start * bk
        a = tl.load(x + m[:, None] * 2048 + kk[None, :], m[:, None] < rows, other=0)
        b = tl.load(w + n[None, :] * 2048 + kk[:, None])
        acc = tl.dot(a, b, acc)
    tl.store(y + m[:, None] * 2048 + n[None, :], acc, m[:, None] < rows)


def digest(tensor):
    return sha256(tensor.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def main(model, captures):
    index = json.loads((model / "model.safetensors.index.json").read_text())
    shard = model / index["weight_map"][KEY]
    with shard.open("rb") as file:
        size = int.from_bytes(file.read(8), "little")
        info = json.loads(file.read(size))[KEY]
    if info["dtype"] != "BF16" or info["shape"] != [2048, 4096]:
        raise ValueError("invalid checkpoint weight descriptor")
    weights = np.memmap(shard, mode="r", dtype="<i2", shape=(2048, 4096),
                        offset=8 + size + info["data_offsets"][0])
    output = {}
    for rank in range(2):
        device = torch.device("cuda", rank)
        if torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx1201":
            raise ValueError("expected gfx1201 on both ranks")
        torch.cuda.set_device(device)

        def operand(name):
            path = captures / f"layer5-solo-candidate0-trace-projection-{name}-{rank}.bin"
            return torch.from_numpy(np.fromfile(path, dtype="<i2")).view(torch.bfloat16).to(device)

        x, expected = operand("input")[None, :], operand("local")
        w = torch.from_numpy(weights[:, rank*2048:(rank+1)*2048].copy()).view(torch.bfloat16).to(device)
        stock = torch.nn.functional.linear(x, w)[0]
        if digest(expected) != digest(stock):
            raise ValueError(f"ordinary library M1 changed frozen oracle on rank {rank}")
        outcomes = {}
        for block in (16, 32, 64):
            y = torch.empty_like(x)
            compiled = project[(1, 128)](x, w, y, 1, block, num_warps=4)
            data = y[0].view(torch.int16)
            wrong = torch.nonzero(data != expected.view(torch.int16)).flatten().tolist()
            isa = compiled.asm.get("amdgcn", "")
            outcomes[block] = dict(differing=len(wrong), first_indices=wrong[:12],
                                   sha256=digest(y[0]), wmma="v_wmma" in isa,
                                   isa_sha256=sha256(isa.encode()).hexdigest())
        output[rank] = dict(stock=digest(stock), activation=digest(x[0]), weight=digest(w), outcomes=outcomes)
    return output


if __name__ == "__main__":
    print(json.dumps(main(*map(Path, sys.argv[1:])), indent=2))
