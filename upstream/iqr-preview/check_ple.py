"""Bounded disk reader exercise without a distributed worker or model startup."""

import glob

import torch
from ple import bind_ple
from radiance_iqr import index
from vllm.models.qwen4_exp.common.ngram_embedding import (
    Qwen4ExpPLEFp8EmbeddingMethod as FP8,
)
from vllm.models.qwen4_exp.nvidia.ngram_embedding import (
    Qwen4ExpPLEDiskOffloadEmbedding as Disk,
)

torch.set_num_threads(2)
assert torch.cuda.device_count() == 1
with open(glob.glob("/models/*.rad")[0], "rb") as f:
    w = index(f)["blk.1.ple_ngram.weight"]
    rows, width = w.shape
    ids = torch.tensor(
        [
            [
                0,
                1,
                31,
                32,
                33,
                rows - 1,
                rows - 2,
                0,
                1,
                2,
                1023,
                1024,
                rows // 2,
                rows // 2 - 1,
                31,
                32,
            ]
        ]
    )
    ref = torch.frombuffer(
        bytearray(
            b"".join(w.read(f, 0, i * width, width) for i in ids.flatten().tolist())
        ),
        dtype=torch.uint8,
    ).view(1, 16, width)
    for reader in ("buffered", "io_uring"):
        layer = Disk.__new__(Disk)
        torch.nn.Module.__init__(layer)
        layer.org_vocab_size = rows
        layer._reader = reader
        layer._reader_threads = 1
        layer._reader_queue_depth = 16
        layer._dummy = layer._bound = False
        layer._shards = {"weight": {}}
        layer._sources = {}
        layer._fds = {}
        layer._direct_fds = {}
        layer.weight = torch.empty(0, width, dtype=torch.float8_e4m3fn)
        layer.weight_scale = torch.zeros(1, device="cuda")
        host = torch.empty_like(ref, pin_memory=True)
        layer._planes = {"weight": (None, host)}
        layer._distinct_rows = {"weight": torch.empty_like(host).flatten(0, 1)}
        bind_ple(layer, f, w)
        assert bool(layer._direct_fds) == (reader == "io_uring")
        layer._gather_host_rows(ids)
        assert torch.equal(ref, host)
        actual = FP8.dequantize(
            None, layer, host.cuda().view(torch.float8_e4m3fn), torch.bfloat16
        )
        assert torch.equal(
            actual.cpu(),
            ref.view(torch.float8_e4m3fn).float().mul(0.005126953125).bfloat16(),
        )
        print(
            reader,
            layer._sources["weight"][1].tolist(),
            layer.weight_scale.item(),
            actual.numel(),
            "exact",
        )
