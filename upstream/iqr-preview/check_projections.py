"""Check attention packing against original HF weights and time separate vs joined QKV."""

import ctypes
import glob
import json

import torch
from dense import Dense
from projections import QKV, PackedLinear, gdn_ba
from radiance_iqr import index
from safetensors import safe_open

torch.set_num_threads(2)
torch.manual_seed(35)
assert torch.cuda.device_count() == 1 and torch.cuda.get_device_properties(
    0
).gcnArchName.startswith("gfx1201")
plugin = ctypes.CDLL("/build/radiance_home/kernels/libr4d.so")
adapter = ctypes.CDLL("/routed.so")

with open("/hf/model.safetensors.index.json") as fp:
    files = json.load(fp)["weight_map"]


def hf(layer, name):
    key = f"model.language_model.layers.{layer}.{name}.weight"
    with safe_open("/hf/" + files[key], framework="pt") as s:
        return s.get_tensor(key)


def elapsed(fn):
    for _ in range(5):
        fn()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(50):
        fn()
    b.record()
    b.synchronize()
    return round(a.elapsed_time(b) * 20, 2)


with open(glob.glob("/models/*.rad")[0], "rb") as f:
    weights = index(f)
    for layer in range(40):
        prefix = f"blk.{layer}."
        if prefix + "ssm_ab.weight" in weights:
            ref = torch.cat([hf(layer, "linear_attn.in_proj_" + p) for p in "ba"])
            assert torch.equal(gdn_ba(f, weights[prefix + "ssm_ab.weight"]), ref), layer
        else:
            QKV(weights, layer)
            ref = hf(layer, "self_attn.indexer.index_qk_proj")
            raw = weights[prefix + "qsa_qk.weight"].read(f, 0)
            assert torch.equal(
                torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).view_as(ref), ref
            ), layer
    print("40 layers BA or QSA checked")
    qkv = QKV(weights, 3)
    joined = PackedLinear(plugin, adapter, f, qkv)
    parts = [Dense(plugin, adapter, f, w) for w in qkv.parts]
    gdn = PackedLinear(plugin, adapter, f, weights["blk.1.ssm_inz.weight"])
    for layer, op, names in [
        (1, gdn, ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"]),
        (3, joined, ["self_attn." + s + "_proj" for s in "qkv"]),
    ]:
        x = torch.randn(32, 2048, device="cuda", dtype=torch.bfloat16)
        y = op(x)[0].float()
        offset = 0
        for name in names:
            ref = x.float() @ hf(layer, name).cuda().float().T
            rel = (
                (y[:, offset : offset + ref.size(1)] - ref).norm() / ref.norm()
            ).item()
            print(name, rel)
            assert rel < 0.04
            offset += ref.size(1)
        assert offset == y.size(1)
    for m in (1, 8, 65, 128, 1024):
        x = torch.randn(m, 2048, device="cuda", dtype=torch.bfloat16)

        def separate(x=x):
            return torch.cat([p(x) for p in parts], dim=1)

        def fused(x=x):
            return joined(x)[0]

        diff = (separate() != fused()).sum().item()
        print(m, "different", diff)
        assert not diff
        print(m, "us separate/joined", elapsed(separate), elapsed(fused))
        graphs = []
        ys = []
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for fn in (separate, fused):
                fn()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    ys.append(fn())
                graphs.append(graph)
            x.normal_()
            for graph in graphs:
                graph.replay()
            assert torch.equal(ys[0], ys[1]) and torch.equal(ys[1], separate())
            print(m, "graph us separate/joined", *(elapsed(g.replay) for g in graphs))
        stream.synchronize()
