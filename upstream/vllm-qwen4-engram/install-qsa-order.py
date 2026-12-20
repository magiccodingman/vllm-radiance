"""Install the opt-in IE-027 ordering path only on the audited AMD source."""

import hashlib
import sys
from pathlib import Path

SOURCE = "9c446db0ffaca7e4cace86c53f8cf2e21469ad5dc429ddeeef105345bc760343"
FLAG = "from os import getenv as _radiance_getenv\n"
ANCHOR = "        expand_qsa_block_indices_cuda(\n            blocks,\n"
HOOK = """        if _RADIANCE_QSA_ORDER:
            _radiance_order_selection(
                blocks, visible_blocks, logits, has_prefill, token_topk, compress_ratio,
                fused=_RADIANCE_QSA_FUSED,
            )
"""


def install(root):
    ops = root / "vllm/models/qwen4_exp/amd/ops"
    source = ops / "qsa.py"
    payload = source.read_bytes()
    if hashlib.sha256(payload).hexdigest() != SOURCE:
        raise ValueError("Unexpected AMD QSA source")
    text = payload.decode()
    if text.count(FLAG) != 1 or text.count(ANCHOR) != 1:
        raise ValueError("AMD QSA selection boundary changed")
    text = text.replace(FLAG, FLAG + '''
from .radiance_qsa_order import order_selection as _radiance_order_selection
_RADIANCE_QSA_FUSED = _radiance_getenv("RADIANCE_QWEN4_QSA_FUSED_DECODE") == "1"
_RADIANCE_QSA_ORDER = _radiance_getenv("RADIANCE_QWEN4_QSA_ORDER") == "1"
''').replace(ANCHOR, HOOK + ANCHOR)
    helper = Path(__file__).with_name("radiance_qsa_order.py")
    code = helper.read_bytes()
    compile(code, str(helper), "exec")
    compile(text, str(source), "exec")
    with (ops / helper.name).open("xb") as dest:
        dest.write(code)
    source.write_text(text)


if __name__ == "__main__":
    install(Path(sys.argv[1]))
