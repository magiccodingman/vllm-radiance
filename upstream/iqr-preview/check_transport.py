"""Matched GPU-1-only stable scatter and inverse gather screen on layer 22."""

import ctypes
import glob
import json

import torch
from iqr_transport import Transport, torch_gather, torch_order
from radiance_iqr import index
from routed import Routed

torch.set_num_threads(2)
torch.manual_seed(351)
assert torch.cuda.device_count() == 1
assert torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1201")
path = "/build/radiance_home/kernels/libr4d.so"


def compare(label, m, arms, cycles):
    graphs = []
    outputs = []
    for op in arms:
        ref = op()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            out = op()
        g.replay()
        torch.testing.assert_close(out, ref, atol=0, rtol=0)
        graphs.append(g)
        outputs.append(out)
    # Require the native sort arm to be bit-identical, screen reduction drift separately.
    torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)
    diffs = []
    for candidate in outputs[1:]:
        error = candidate.float() - outputs[0].float()
        rel = error.norm() / outputs[0].float().norm().clamp_min(1e-12)
        assert rel < 0.001 and candidate.isfinite().all()
        diffs.append(
            {
                "different": int(error.count_nonzero()),
                "relative_l2": float(rel),
                "max": float(error.abs().max()),
            }
        )
    samples = [[], [], []]
    for j in [0, 1, 2, 2, 1, 0]:
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        a.record()
        for _ in range(cycles):
            graphs[j].replay()
        b.record()
        b.synchronize()
        samples[j].append(1000 * a.elapsed_time(b) / cycles)
    print(
        "IQROUTE",
        json.dumps(
            {"unit": label, "m": m, "us": samples, "errors": diffs, "cycles": cycles}
        ),
        flush=True,
    )
    return graphs, outputs


def exercise():
    with open(glob.glob("/models/*.rad")[0], "rb") as f:
        packed = Routed(
            path,
            "/routed.so",
            ctypes.CDLL("/oracle.so"),
            f,
            index(f),
            22,
            list(range(256)),
            workers=8,
        )
    native = Transport(packed.plugin)

    def mode(which):
        packed.transport = None if which == "torch" else native
        packed.route_mode = which

    for m in (1, 8, 32, 64, 128, 2048):
        ids = torch.rand((m, 256), device="cuda").topk(8).indices.int()
        ids[0, :4] = torch.tensor([91, 107, 140, 183], device="cuda")
        orig = ids.clone()
        probs = torch.randn((m, 8), device="cuda").softmax(-1)
        x = torch.randn((m, 2048), device="cuda", dtype=torch.bfloat16)
        down = torch.randn((m * 8, 2048), device="cuda", dtype=torch.bfloat16)

        def combine(which, ids=ids, down=down, probs=probs):
            if which == "torch":
                order, _ = torch_order(ids, 256)
            else:
                order, _, inv = native.order(ids)
                if which == "both":
                    return native.gather(down, inv, probs)
            return torch_gather(down, order, probs)

        def layer(which, x=x, ids=ids, probs=probs):
            mode(which)
            return packed(x, ids, probs)

        modes = ("torch", "scatter", "both")
        compare("transport", m, [lambda w=w, fn=combine: fn(w) for w in modes], 50)
        graphs, outputs = compare(
            "expert", m, [lambda w=w, fn=layer: fn(w) for w in modes], 20
        )
        for changed in (orig.flip(1), orig.new_zeros(orig.shape), orig):
            ids.copy_(changed)
            probs[0].fill_(0 if not ids[0].any() else 0.125)
            order, offsets, inv = native.order(ids)
            baseline, reference = torch_order(ids, 256)
            assert torch.equal(order, baseline) and torch.equal(offsets, reference)
            assert torch.equal(order[inv.long()], torch.arange(m * 8, device="cuda"))
            for i, g in enumerate(graphs):
                g.replay()
                torch.testing.assert_close(outputs[i], layer(modes[i]), atol=0, rtol=0)
            torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)
        print("IQROUTE_CHECK", m, "pass", flush=True)


with torch.cuda.stream(torch.cuda.Stream()):
    exercise()
