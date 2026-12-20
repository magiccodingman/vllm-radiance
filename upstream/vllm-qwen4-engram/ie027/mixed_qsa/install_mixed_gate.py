"""IE-027 experimental extension for mixed batches with verified row ownership."""
from hashlib import sha256
from pathlib import Path
import sysconfig

BASE = "9ecd284521f94eba96da42bb836541cc9f507a3a85afcab94cc626490ea06025"
RESULT = "5053489c250f2db64d4a6c00b9a691c6897bf2ee9bebb1449525182a3ed28ac0"


def install(path):
    source = path.read_bytes()
    if sha256(source).hexdigest() != BASE:
        raise ValueError("expected the R140 scalar decode gate")
    anchor = b"(width > 8 and m == 1 and k == 2048)"
    if source.count(anchor) != 1:
        raise ValueError("mixed batch dispatch changed")
    # The enclosing guard requires a live two-owner scope. Delegate both
    # portions to stock dispatch at their own row counts.
    candidate = source.replace(
        anchor, b"((width > 8 or width in (1, 4)) and m == 1 and k == 2048)"
    )
    if sha256(candidate).hexdigest() != RESULT:
        raise ValueError("mixed gate differs from R149")
    compile(candidate, str(path), "exec")
    path.write_bytes(candidate)


if __name__ == "__main__":
    install(Path(sysconfig.get_path("purelib")) / "vllm/model_executor/layers/utils.py")
