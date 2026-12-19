"""Screen PR 74287 against its unchanged fallback on the same TP1 HC site."""

import glob
import json

import torch
from radiance_iqr import index
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.models.qwen4_exp.amd import model
from vllm.models.qwen4_exp.amd.ops.hc_rdna4 import hc_rdna4_counters
from vllm.v1.worker.workspace import init_workspace_manager


def measure(graph):
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    start.record()
    for _ in range(100):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 10


@torch.inference_mode()
def run(f, w, site):
    cfg = model.HyperConnectionConfig(
        hidden_size=2048,
        hc_count=4,
        hc_lowrank=256,
        hc_per_branch_norm=True,
        params_dtype=torch.bfloat16,
    )
    with torch.device("cuda"):
        hc = model.GatedResidual(cfg)

    def read(key):
        weight = w[site + "_" + key + ".weight"]
        assert weight.encoding == 0
        return torch.frombuffer(
            bytearray(weight.read(f, 0)), dtype=torch.bfloat16
        ).view(weight.shape)

    hc.hc_norm.weight.copy_(read("norm"))
    down = hc.input_mix_weight_down_block_inject.weight
    down.zero_()
    down[:260].copy_(torch.cat([read("down"), read("inject")]))
    hc.input_mix_weight_up.weight.copy_(read("up"))
    hc.process_weights_after_loading()
    assert not hc.hc_two_stage_max_tokens and hc.hc_rdna4_max_tokens == 32
    for m in [1, 4, 8, 16, 32, 33]:
        inputs = [
            torch.randn(m, n, dtype=torch.bfloat16, device="cuda")
            for n in (8192, 2048, 4)
        ]
        if m == 33:
            assert hc._hc_rdna4(*inputs) is None
            continue
        outputs = []
        graphs = []
        for cutoff in (0, 32):
            hc.hc_rdna4_max_tokens = cutoff
            assert (hc._hc_rdna4(*inputs) is not None) == bool(cutoff)
            hc.combine_and_mix(*inputs)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                outputs.append(hc.combine_and_mix(*inputs))
            graphs.append(graph)
        for x in inputs:
            x.normal_()
        for cutoff, g, out in zip((0, 32), graphs, outputs, strict=True):
            hc.hc_rdna4_max_tokens = cutoff
            g.replay()
            ref = hc.combine_and_mix(*inputs)
            assert all(torch.equal(a, b) for a, b in zip(ref, out, strict=True))
        times = [measure(graphs[i]) for i in (0, 1, 1, 0)]
        assert not hc_rdna4_counters().count_nonzero().item()
        assert torch.equal(outputs[0][0], outputs[1][0])
        errors = []
        for a, b in zip(*outputs, strict=True):
            assert torch.isfinite(b).all().item()
            errors.append(((a.float() - b.float()).norm() / a.float().norm()).item())
        print(
            "HCRESULT",
            json.dumps({"site": site, "m": m, "us_abba": times, "relative_l2": errors}),
            flush=True,
        )


torch.set_num_threads(1)
torch.manual_seed(74287)
assert torch.cuda.device_count() == 1
init_workspace_manager(torch.device("cuda:0"))
with (
    open(glob.glob("/models/*.rad")[0], "rb") as f,
    set_current_vllm_config(VllmConfig()),
    torch.cuda.stream(torch.cuda.Stream()),
):
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )

    init_distributed_environment(
        world_size=1,
        rank=0,
        local_rank=0,
        distributed_init_method="file:///tmp/iqr-hc-init",
    )
    initialize_model_parallel(1, 1)
    weights = index(f)
    try:
        for site in ("blk.3.ffn_hc", "blk.4.attn_hc"):
            run(f, weights, site)
        print("HC fallback 33 passed")
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()
