import sysconfig
from pathlib import Path
from types import SimpleNamespace

import torch

path = Path(sysconfig.get_path("purelib")) / "vllm/model_executor/layers/utils.py"
src = path.read_text()
start = src.index("    if (\n        _RADIANCE_GROUP4")
end = src.index("    if use_skinny_n5to8:", start)
logger = SimpleNamespace(info_once=lambda *args: None)
calls = []
def rocm_unquantized_gemm_impl(x, weight):
    calls.append(len(x))
    return x[:, :1]


exec("def run(x, weight, n, k, m, bias=None):\n" + src[start:end])
x = torch.arange(8).to(torch.bfloat16)[:, None].expand(-1, 2048).contiguous()
_RADIANCE_GROUP4 = use_skinny_n5to8 = _radiance_gate4 = True
lmhead_skinny_guard_permits = lambda w, n: True
assert torch.equal(run(x, None, 8, 2048, 1), x[:, :1])
assert calls == [4, 4]
for n, k, m in [(4, 2048, 1), (8, 512, 1), (8, 2048, 2)]:
    assert run(x, None, n, k, m) is None
assert run(x, None, 8, 2048, 1, 1) is None
_radiance_gate4 = False
assert run(x, None, 8, 2048, 1) is None
assert calls == [4, 4]
assert run(x, None, 8, 2048, 256) is not None
print("gate4 shape controls passed")
