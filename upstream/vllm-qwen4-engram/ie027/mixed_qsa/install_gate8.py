"""IE-027 R140. Extend only the opt-in BF16 four-row dispatch."""
from hashlib import sha256
from pathlib import Path
import sysconfig

BASE = "f59f4a05ce18d3697b397c2fe295530d3e14c107fbbe5da8c4793cff9de597ae"
RESULT = "9ecd284521f94eba96da42bb836541cc9f507a3a85afcab94cc626490ea06025"


def install(path):
    source = path.read_bytes()
    if sha256(source).hexdigest() != BASE:
        raise ValueError("expected R61 layers/utils.py")
    anchor = b"and x.is_contiguous() and m > 8\n        and lmhead_skinny_guard_permits(weight, 4)"
    if source.count(anchor) != 1:
        raise ValueError("group4 guard drift")
    candidate = source.replace(
        anchor, anchor.replace(b"m > 8", b"(m > 8 or (m == 1 and k == 2048))")
    )
    if sha256(candidate).hexdigest() != RESULT:
        raise ValueError("candidate differs from R140")
    compile(candidate, str(path), "exec")
    path.write_bytes(candidate)


if __name__ == "__main__":
    install(Path(sysconfig.get_path("purelib")) / "vllm/model_executor/layers/utils.py")
