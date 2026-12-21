"""Compare native output with blockwise CPU dot products for real Qwen4 INT8 matrices."""

import ctypes
import glob

import torch
from dense import Dense
from radiance_iqr import index

torch.set_num_threads(2)
torch.manual_seed(35)
assert torch.cuda.device_count() == 1 and torch.cuda.get_device_properties(
    0
).gcnArchName.startswith("gfx1201")
plugin = ctypes.CDLL("/build/radiance_home/kernels/libr4d.so")
adapter = ctypes.CDLL("/routed.so")
with open(glob.glob("/models/*.rad")[0], "rb") as f:
    weights = index(f)
    for key in [
        "blk.0.ffn_gate_up_shexp",
        "blk.0.ffn_down_shexp",
        "blk.0.ssm_inz",
        "blk.0.ssm_out",
        "blk.3.attn_qg",
        "blk.3.attn_k",
        "blk.3.attn_v",
        "blk.3.attn_output",
        "output",
    ]:
        w = weights[key + ".weight"]
        op = Dense(plugin, adapter, f, w)
        n, k = w.shape
        ids = [0, 15, 16, n // 2, n - 1]

        def rows(j, dt, stride, w=w, ids=ids):
            return torch.stack(
                [
                    torch.frombuffer(
                        bytearray(w.read(f, j, i * stride, stride)), dtype=dt
                    )
                    for i in ids
                ]
            )

        codes = rows(0, torch.int8, k).float().reshape(len(ids), -1, 128)
        scales = rows(1, torch.bfloat16, k // 64).float()
        for m in (1, 8, 65, 128):
            x = torch.randn(m, k, dtype=torch.bfloat16)
            xg = x.cuda()
            out = op(xg)
            assert out.isfinite().all()
            h = x.float().view(-1, 128)
            if w.encoding == 6:
                for step in (1, 2, 4, 8, 16, 32, 64):
                    a, b = h.view(-1, 2, step).unbind(1)
                    h = torch.stack([a + b, a - b], 1)
            h = h.reshape(m, -1, 128)
            s = h.abs().amax(-1) / 127
            q = (h / s.unsqueeze(-1)).round().clamp(-127, 127)
            ref = (torch.einsum("mgk,ngk->mng", q, codes) * s[:, None, :] * scales).sum(
                -1
            )
            delta = (out[:, ids].cpu().float() - ref).norm() / ref.norm()
            print(key, m, delta.item(), flush=True)
            assert delta < 0.01
