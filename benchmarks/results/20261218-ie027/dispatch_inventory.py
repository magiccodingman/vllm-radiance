"""Shape-only log for the eager control. No tensor data or device synchronization."""
from hashlib import sha256
from pathlib import Path
import sys

PIN = "441366cbb7abbcdbfd22ab2ad3e221f29c56ca12a2009e7fe7a5671414f87f31"


def patch(data):
    if sha256(data).hexdigest() != PIN:
        raise ValueError("unexpected wrapper")
    src = data.decode()
    for point, tag in [
        ("        return gemm_a16w16(x, weight, bias)", "aiter"),
        ("        # Delegate both halves", "group4"),
        ("        out = ops.swmmac_gemm(", "swmmac"),
        ("        out = ops.wvSplitK(weight", "splitk"),
    ]:
        if src.count(point) != 1:
            raise ValueError(point)
        src = src.replace(point, f'''        if n in (4, 8):
            logger.info_once(f"IE027 {tag} x={{tuple(x.shape)}} stride={{x.stride()}} w={{tuple(weight.shape)}} bias={{bias is not None}} dtype={{x.dtype}}")
''' + point)
    compile(src, "utils.py", "exec")
    return src


if __name__ == "__main__":
    Path("utils.py").write_text(patch(Path(sys.argv[1]).read_bytes()))
