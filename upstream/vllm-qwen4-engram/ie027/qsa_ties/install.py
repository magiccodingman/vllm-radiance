"""Install the exact R169 trial on the reviewed QSA ordering helper only."""
from hashlib import sha256
from pathlib import Path
import sysconfig

BEFORE = "38a77809ba68196812b20d93e3e0ef7cee79e84a6241581d8f3919d1b4fedb4e"
AFTER = "8fa4818e7f4528033b0496a9a0664cf988104765de9bfe2ac6fc2acea7591525"


def install(path):
    original = path.read_bytes()
    if sha256(original).hexdigest() != BEFORE:
        raise ValueError("Unexpected QSA ordering source")
    text = original.decode().replace("import triton\n", '''import os

_STABLE = os.getenv("RADIANCE_QSA_STABLE_TIES") == "1"

import triton
''')
    text = text.replace("    if fused and not has_prefill:", '''    if _STABLE and not has_prefill:
        repaired = stable_membership(blocks, visible, scores)
        blocks.copy_(ordered_competitive_blocks(repaired, visible))
        return
    if fused and not has_prefill:''')
    payload = (text + "\n\n" + Path(__file__).with_name("membership.py.inc").read_text()).encode()
    if sha256(payload).hexdigest() != AFTER:
        raise ValueError("Unqualified membership implementation")
    compile(payload, str(path), "exec")
    path.write_bytes(payload)


if __name__ == "__main__":
    install(Path(sysconfig.get_path("purelib")) /
            "vllm/models/qwen4_exp/amd/ops/radiance_qsa_order.py")
