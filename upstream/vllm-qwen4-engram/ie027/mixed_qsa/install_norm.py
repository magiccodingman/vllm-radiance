"""Extend the installed norm4 operand contract to mixed4 ownership."""
from hashlib import sha256
from pathlib import Path
import sysconfig

BASE = "3bd52b50e6efc02bd11b7dd62306fbeb56400a423cf4fbaa49fbe1001cadc746"
CANDIDATE = "198f5054e17138f25b827233f5fff6f6a6a6240b4fb651f7397494ecb0a2e715"


def patch(data):
    if sha256(data).hexdigest() != BASE:
        raise ValueError("unexpected norm4 source")
    s = data.decode()
    i = s.index("    if (\n        _norm4_enabled and x.shape")
    j = s.index("    return rmsnorm_fn(", i)
    extra = s[i:j].replace("_norm4_enabled and x.shape == (8, 16, 128)",
                           "_norm4_enabled and width in (1, 4) and x.shape == (len(x), 16, 128)")
    extra = extra.replace("[:4]", "[:width]").replace("[4:]", "[width:]")
    extra = extra.replace('"Radiance GDN norm4 dispatch"',
                          '"Radiance mixed norm rows=%d width=%d", len(x), width')
    s = s[:j] + "    from vllm.radiance_mixed4 import active\n    width = active(len(x))\n" + extra + s[j:]
    if sha256(s.encode()).hexdigest() != CANDIDATE:
        raise ValueError("mixed normalization differs from R55")
    compile(s, "layernorm.py", "exec")
    return s


if __name__ == "__main__":
    path = Path(sysconfig.get_path("purelib")) / "vllm/model_executor/layers/layernorm.py"
    path.write_text(patch(path.read_bytes()))
