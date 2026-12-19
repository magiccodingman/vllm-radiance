"""Experimental four-token GDN normalization geometry on the R14 image."""
from hashlib import sha256
from pathlib import Path
import sysconfig

PIN = "4665111402aa69bb0cf1152ab6b4c2225d985c62a3f72316c0fc4d67e2ad7154"


def patch(data):
    if sha256(data).hexdigest() != PIN:
        raise ValueError("unexpected layernorm source")
    src = data.decode()
    pos = src.index("def _fla_rms_norm_gated(")
    src = src[:pos] + '''from os import getenv as _norm_env
from vllm.logger import init_logger as _norm_logger
_norm4_log = _norm_logger(__name__)
_norm4_enabled = _norm_env("RADIANCE_GDN_NORM4") == "1"


''' + src[pos:]
    pos = src.index("    return rmsnorm_fn(", pos)
    src = src[:pos] + '''    if (
        _norm4_enabled and x.shape == (8, 16, 128)
        and x.dtype == torch.bfloat16 and x.is_contiguous()
        and z is not None and z.shape == x.shape and z.dtype == x.dtype
        and z.stride() == (6144, 128, 1)
        and weight.shape == (128,) and weight.dtype == x.dtype
        and eps == 1e-6 and group_size is None
        and norm_before_gate and activation == "sigmoid"
    ):
        _norm4_log.info_once("Radiance GDN norm4 dispatch")
        return torch.cat((
            rmsnorm_fn(x[:4], weight, None, z=z[:4], eps=eps,
                       group_size=None, norm_before_gate=True, activation="sigmoid"),
            rmsnorm_fn(x[4:], weight, None, z=z[4:], eps=eps,
                       group_size=None, norm_before_gate=True, activation="sigmoid"),
        ), dim=0)

''' + src[pos:]
    compile(src, "layernorm.py", "exec")
    return src


if __name__ == "__main__":
    path = Path(sysconfig.get_path("purelib")) / "vllm/model_executor/layers/layernorm.py"
    path.write_text(patch(path.read_bytes()))
