"""Compose #74287 with the merged 0.35 file for isolated mode-0 tests."""
import hashlib
from pathlib import Path
import subprocess
import sys

SOURCE_SHA = "b953cdf0288cadef1ae96cce14f22c66bfa6a97e796c61d34f1479d70be02a70"
MODULE = Path("vllm/models/qwen4_exp/amd/hyperconnection.py")


def prepare(source, dest):
    data = (source / MODULE).read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA:
        raise ValueError("expected the merged 0.35 HyperConnection source")
    target = dest / MODULE
    (target.parent / "ops").mkdir(parents=True, exist_ok=False)
    target.write_bytes(data)
    patch = Path("upstream/iqr-preview/74287.patch").resolve(strict=True)
    subprocess.run(["git", "apply", str(patch)], cwd=dest, check=True)
    text = target.read_text()
    anchor = "        if not 1 <= hidden_states.shape[0] <= self.hc_rdna4_max_tokens:"
    if text.count(anchor) != 1:
        raise ValueError("unexpected fusion dispatch")
    target.write_text(text.replace(anchor, """        from vllm.radiance_mixed4 import active

        if _RADIANCE_QWEN4_INVARIANT_KV or active(hidden_states.shape[0]):
            return None
""" + anchor))
    for p in (target, target.parent / "ops/hc_rdna4.py"):
        compile(p.read_text(), str(p), "exec")
        print(hashlib.sha256(p.read_bytes()).hexdigest(), p)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
