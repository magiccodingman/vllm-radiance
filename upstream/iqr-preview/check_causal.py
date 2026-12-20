"""FP8 causal attention on the actual QSA cache strides with a permuted page map."""

import json
from types import SimpleNamespace

import torch
from vllm.models.qwen4_exp.amd import model  # noqa: F401 - initialize model before QSA
from vllm.models.qwen4_exp.amd.ops.qsa import qsa_sparse_paged_attention
from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAImpl
from vllm.platforms import current_platform


def fixture(page, prefix, length):
    impl = object.__new__(Qwen4ExpQSAImpl)
    impl.kv_cache_dtype = "fp8"
    impl.head_size = 256
    impl.scale = 256**-0.5
    layer = SimpleNamespace(
        _k_scale=torch.ones(1, device="cuda"),
        _v_scale=torch.ones(1, device="cuda"),
        _k_scale_float=1.0,
        _v_scale_float=1.0,
    )
    seq = prefix + length
    cache = (
        torch.randn((2, 2, page, 512), device="cuda")
        .to(current_platform.fp8_dtype())
        .view(torch.uint8)
    )
    k, v = impl.kv_cache_views(cache)
    table = torch.tensor([[1, 0]], dtype=torch.int32, device="cuda")
    q = torch.randn((length, 16, 256), device="cuda", dtype=torch.bfloat16)
    starts = torch.tensor([0, length], device="cuda", dtype=torch.int32)
    lengths = torch.tensor([seq], device="cuda", dtype=torch.int32)
    out = torch.empty_like(q)

    def dense():
        impl.forward_dense(
            layer,
            q,
            cache,
            out,
            block_table=table,
            query_start_loc=starts,
            max_query_len=length,
            seq_lens=lengths,
            max_seq_len=seq,
        )

    layer._v_scale_float = 2.0
    try:
        dense()
    except NotImplementedError:
        pass
    else:
        raise AssertionError("non-unit FP8 scale was accepted")
    layer._v_scale_float = 1.0
    cols = torch.arange(seq, device="cuda", dtype=torch.int32)
    stop = prefix + torch.arange(length, device="cuda")
    ids = torch.where(cols[None, :] <= stop[:, None], cols[None, :], -1)
    owners = torch.zeros(length, dtype=torch.int32, device="cuda")
    sparse = torch.empty_like(q)

    def original():
        qsa_sparse_paged_attention(q, k, v, ids, table, owners, sparse)

    timings = []
    for fn in (original, dense):
        fn()
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        a.record()
        for _ in range(10):
            fn()
        b.record()
        b.synchronize()
        timings.append(a.elapsed_time(b) * 100)

    def unpack(z):
        return z.float().flip(0).reshape(-1, 2, 256)[:seq].transpose(0, 1)

    # Compute three focal query rows for all heads in FP32 with explicit masking.
    focal = [0, length // 2, length - 1]
    scores = q[focal].float().reshape(3, 2, 8, 256).permute(1, 0, 2, 3).reshape(
        2, -1, 256
    ) @ unpack(k).transpose(1, 2)
    scores = scores.reshape(2, 3, 8, seq) * impl.scale
    scores.masked_fill_(
        cols[None, None, None, :] > stop[focal][None, :, None, None], -torch.inf
    )
    ref = (
        (scores.softmax(-1).reshape(2, -1, seq) @ unpack(v))
        .reshape(2, 3, 8, 256)
        .transpose(0, 1)
        .reshape(3, 16, 256)
    )

    def rel(x, y):
        return float((x.float() - y.float()).norm() / y.float().norm())

    errors = [rel(o[focal], ref) for o in (sparse, out)]
    diff = rel(out, sparse)
    print(
        "IQCAUSAL",
        json.dumps(
            {
                "page": page,
                "prefix": prefix,
                "length": length,
                "sparse_dense_us": timings,
                "focal_rel": errors,
                "all_rel": diff,
            }
        ),
        flush=True,
    )
    assert max(*errors, diff) < 0.015 and torch.isfinite(out).all()


if __name__ == "__main__":
    torch.manual_seed(350)
    assert torch.cuda.device_count() == 1
    for size in (2176, 2304):
        fixture(size, 0, 128)
        fixture(size, size - 48, 128)
        fixture(size, 0, 2048)
