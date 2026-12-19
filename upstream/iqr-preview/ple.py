"""Expose the pinned RAD FP8 Engram plane to vLLM's existing disk reader."""

import os

import torch


@torch.no_grad()
def bind_ple(layer, f, weight):
    rows, width = 160003584, 128
    if (
        weight.encoding != 2
        or weight.shape != (rows, width)
        or tuple(size for _, size in weight.planes) != (rows * width, 2)
        or layer.org_vocab_size != rows
        or layer.weight.shape != (0, width)
        or layer.weight.dtype != torch.float8_e4m3fn
        or layer.weight_scale.numel() != 1
        or layer.weight_scale.dtype != torch.float32
        or layer._dummy
        or layer._bound
        or any(layer._shards.values())
    ):
        raise ValueError("requires empty Qwen4 FP8 disk embedding")
    scale = torch.frombuffer(bytearray(weight.read(f, 1)), dtype=torch.bfloat16).float()
    if not torch.isfinite(scale).all() or scale.item() <= 0:
        raise ValueError("invalid RAD embedding scale")
    offset, length = weight.planes[0]
    # Map the open file privately. vLLM resolves its actual path and keeps
    # the descriptors after bind_file_shards releases the temporary view.
    mapped = torch.from_file(
        f"/proc/self/fd/{f.fileno()}",
        shared=False,
        size=offset + length,
        dtype=torch.uint8,
    )
    view = mapped[offset:].view(torch.float8_e4m3fn).view(rows, width)
    layer.accept_checkpoint_shard(0, view, rows, "weight")
    layer.bind_file_shards()
    fds, bases = layer._sources["weight"]
    if bases.tolist() != [offset] or not os.path.samestat(
        os.fstat(fds.item()), os.fstat(f.fileno())
    ):
        raise RuntimeError("RAD checkpoint binding changed")
    layer.weight_scale.copy_(scale.view_as(layer.weight_scale))
