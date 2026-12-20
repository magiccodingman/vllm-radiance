"""Run next to norm4/check_norm4.py inside the combined experimental image."""
from pathlib import Path
import runpy
from types import SimpleNamespace
import torch
from vllm import radiance_mixed4 as mixed

base = runpy.run_path(str(Path(__file__).resolve().parents[1] / "norm4/check_norm4.py"))
run = base["run"]
calls = base["calls"]
w = base["w"]
mixed._ENABLED = True
run.__globals__["_norm4_enabled"] = True

for width in (1, 4):
    n = width + 57
    x = torch.randn(n, 16, 128, dtype=torch.bfloat16)
    z = torch.randn(n, 48, 128, dtype=x.dtype)[:, 32:]
    batch = SimpleNamespace(num_tokens=n, num_tokens_after_padding=n, num_reqs=2,
        num_reqs_after_padding=2, num_draft_tokens=width-1, has_prefill=True,
        is_prefilling_np=[False, True], query_start_loc_np=[0, width, n],
        cu_num_logits_np=[0, width, width+1], req_ids=["decode", "prompt"])
    calls.clear()
    with mixed.scope(batch, "NONE"):
        assert torch.equal(run(x, z, w), x + z)
        run(x, z.contiguous(), w)
        run(x, z, w, eps=1e-5)
        run(x, z, w, activation="silu")
        run(x[:-1], z[:-1], w)
    run(x, z, w)
    assert calls == [width, 57, n, n, n, n-1, n], calls
print("mixed normalization ownership and fallback checks passed")
