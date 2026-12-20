"""Experimental RDNA4 BF16 eight-row dispatch using the native four-row path."""
from hashlib import sha256
from pathlib import Path
import sysconfig

SOURCE = "73de70b9397383a1ae16bf9dd89fae230acad5a0eeae56007232e04f4e7b73f2"
ENTRY = "def rocm_unquantized_gemm_impl("
ANCHOR = "    if use_skinny_n5to8:\n"
FLAG = '''from os import getenv as _radiance_group4_getenv
_RADIANCE_GROUP4 = _radiance_group4_getenv("RADIANCE_RDNA4_BF16_GROUP4") == "1"


'''
HOOK = '''    if (
        _RADIANCE_GROUP4 and use_skinny_n5to8 and n == 8
        and x.dtype == torch.bfloat16 and bias is None
        and x.is_contiguous() and m > 8
        and lmhead_skinny_guard_permits(weight, 4)
    ):
        # Delegate both halves to stock dispatch. Never couple rows across calls.
        return torch.cat((rocm_unquantized_gemm_impl(x[:4], weight),
                          rocm_unquantized_gemm_impl(x[4:], weight)), dim=0)

'''


def patch(data):
    if sha256(data).hexdigest() != SOURCE:
        raise ValueError("unexpected ROCm dispatch source")
    text = data.decode()
    if text.count(ENTRY) != 1 or text.count(ANCHOR) != 1:
        raise ValueError("ROCm dispatch boundary changed")
    text = text.replace(ENTRY, FLAG + ENTRY).replace(ANCHOR, HOOK + ANCHOR)
    compile(text, "utils.py", "exec")
    return text


if __name__ == "__main__":
    path = Path(sysconfig.get_path("purelib")) / "vllm/model_executor/layers/utils.py"
    path.write_text(patch(path.read_bytes()))
