"""Native TP1 check, only on a dedicated assigned GPU."""

import ctypes
import glob

import torch
from iq5r_experts import expert
from radiance_iqr import index
from routed import Routed
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    MoEActivation,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager
from vllm_iqr import IQ5RLayerConfig, RoutedExperts

torch.set_num_threads(2)
torch.manual_seed(35)
assert torch.cuda.device_count() == 1
assert torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1201")
with open(glob.glob("/models/*.rad")[0], "rb") as f:
    weights = index(f)
    layer = 22
    ids = list(range(256))
    packed = Routed(
        "/build/radiance_home/kernels/libr4d.so",
        "/routed.so",
        ctypes.CDLL("/oracle.so"),
        f,
        weights,
        layer,
        ids,
    )
    pool = [0, 1, 2, 3, 4, 5, 6, 7, 91, 107, 140, 183]
    refs = {i: expert(weights, f, layer, i, 1, 0) for i in pool}
    assert set(packed.protected) == set(pool[-4:])
    parallel = FusedMoEParallelConfig(
        tp_size=1,
        pcp_size=1,
        dp_size=1,
        ep_size=1,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=0,
        sp_size=1,
        use_ep=False,
        all2all_backend="naive",
        enable_eplb=False,
    )
    config = FusedMoEConfig(
        num_experts=256,
        experts_per_token=8,
        hidden_dim=2048,
        intermediate_size=512,
        num_local_experts=256,
        num_logical_experts=256,
        activation=MoEActivation.SILU,
        device=packed.device,
        routing_method=RoutingMethodType.Renormalize,
        moe_parallel_config=parallel,
        in_dtype=torch.bfloat16,
    )
    manager = ExpertMapManager(2048, 8, 256, 0, None, parallel, "linear", False)
    prefix = f"language_model.model.layers.{layer}.mlp.experts.routed_experts"
    experts = RoutedExperts(
        prefix, torch.bfloat16, config, IQ5RLayerConfig(prefix, packed), manager
    )

    def op(x, ids, probs):
        return experts.forward_modular(x, probs, ids)

    for m in (1, 8, 128):
        x = torch.randn(m, 2048, dtype=torch.bfloat16)
        idx = torch.tensor(pool)[torch.rand(m, len(pool)).argsort(-1)[:, :8]]
        probs = torch.rand(m, 8).softmax(-1)
        device_args = [v.cuda() for v in (x, idx, probs)]
        out = op(*device_args).cpu().float()
        packed.sparse = False
        dense = op(*device_args).cpu().float()
        packed.sparse = True
        delta = ((out - dense).norm() / dense.norm()).item()
        print("sparse_vs_dense", m, delta, flush=True)
        assert delta < 0.01
        ref = torch.zeros_like(out)
        for i, w in refs.items():
            gate, up = (x.float() @ w["w13_weight"].T).chunk(2, -1)
            y = (torch.nn.functional.silu(gate) * up) @ w["w2_weight"].T
            ref += y * ((idx == i) * probs).sum(-1, keepdim=True)
        err = ((out - ref).norm() / ref.norm()).item()
        print("relative_l2", m, err, flush=True)
        assert err < 0.03
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            op(*device_args)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                replay = op(*device_args)
            for routes in (idx, idx.flip(1), torch.arange(8).expand(m, 8), idx):
                device_args[1].copy_(routes)
                expected = op(*device_args)
                graph.replay()
                torch.testing.assert_close(replay, expected, atol=0, rtol=0)
            print("graph replay passed", m, flush=True)

    # Compare the same layer with no protected IDs selected. A second graph
    # omits the dead BF16 work only on this known, restricted route set.
    choices = torch.tensor([i for i in ids if i not in packed.protected])
    for m in (1, 4, 128, 2048):
        x = torch.randn(m, 2048, device="cuda", dtype=torch.bfloat16)
        indices = choices[torch.rand(m, len(choices)).topk(8).indices].cuda()
        probs = torch.rand(m, 8, device="cuda").softmax(-1)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graphs = []
            outputs = []
            original = packed.protected
            try:
                for subset in (original, {}):
                    packed.protected = subset
                    op(x, indices, probs)
                    gr = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gr, stream=stream):
                        outputs.append(op(x, indices, probs))
                    graphs.append(gr)
                    gr.replay()
            finally:
                packed.protected = original
            torch.testing.assert_close(*outputs, atol=0, rtol=0)
            for j in (0, 1, 1, 0):
                a, b = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                a.record()
                for _ in range(20):
                    graphs[j].replay()
                b.record()
                b.synchronize()
                print(
                    "graph_us",
                    m,
                    "full" if j == 0 else "iq_only",
                    round(a.elapsed_time(b) * 50, 2),
                    flush=True,
                )

        # Realistic spread with guaranteed BF16 hits, same tensors for both paths.
        indices = torch.rand(m, 256, device="cuda").topk(8).indices
        indices[0] = torch.tensor(pool[-8:], device="cuda")
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graphs = []
            outputs = []
            for sparse in (False, True):
                packed.sparse = sparse
                expected = op(x, indices, probs)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    outputs.append(op(x, indices, probs))
                graph.replay()
                torch.testing.assert_close(outputs[-1], expected, atol=0, rtol=0)
                graphs.append(graph)
            base, candidate = [t.float() for t in outputs]
            row_rel = (candidate - base).norm(dim=-1) / base.norm(dim=-1)
            print("mixed_max_row_l2", m, row_rel.max().item(), flush=True)
            assert row_rel.max().item() < 0.01
            for j in (0, 1, 1, 0):
                a, b = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                a.record()
                for _ in range(20):
                    graphs[j].replay()
                b.record()
                b.synchronize()
                print(
                    "mixed_graph_us",
                    m,
                    "sparse" if j else "dense",
                    round(a.elapsed_time(b) * 50, 2),
                    flush=True,
                )
