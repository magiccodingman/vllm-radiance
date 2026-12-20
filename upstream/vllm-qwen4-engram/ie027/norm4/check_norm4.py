from pathlib import Path
import sysconfig
from types import SimpleNamespace
import torch

src = (Path(sysconfig.get_path("purelib")) / "vllm/model_executor/layers/layernorm.py").read_text()
i = src.index("    if (\n        _norm4_enabled")
j = src.index("def _fla_rms_norm_gated_fake", i)
_norm4_log = SimpleNamespace(info_once=lambda *args: None)
calls = []


def rmsnorm_fn(x, weight, bias, *, z, **kwargs):
    calls.append(len(x))
    return x + z


exec("def run(x, z, weight, eps=1e-6, group_size=None, norm_before_gate=True, activation='sigmoid'):\n"+src[i:j])
x = torch.randn(8, 16, 128, dtype=torch.bfloat16)
z = torch.randn(8, 48, 128, dtype=x.dtype)[:, 32:]
w = torch.ones(128, dtype=x.dtype)
_norm4_enabled = True
assert torch.equal(run(x,z,w), x+z)
run(x,z.contiguous(),w)
run(x,z,w,activation="silu")
run(x[:4],z[:4],w)
_norm4_enabled = False
run(x,z,w)
assert calls == [4,4,8,8,4,8], calls
print("norm4 controls passed")
