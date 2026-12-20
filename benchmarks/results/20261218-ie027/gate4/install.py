"""Single-output extension of the opt-in group-four RDNA4 dispatch."""
from hashlib import sha256
from pathlib import Path
import sysconfig

PIN = "441366cbb7abbcdbfd22ab2ad3e221f29c56ca12a2009e7fe7a5671414f87f31"


def patch(data):
    if sha256(data).hexdigest() != PIN:
        raise ValueError("unexpected group-four source")
    text = data.decode()
    anchor = "and x.is_contiguous() and m > 8"
    point = "        # Delegate both halves"
    if text.count(anchor) != 1 or text.count(point) != 1:
        raise ValueError("changed dispatch")
    text = text.replace(anchor, """and x.is_contiguous() and (
            m > 8 or (m == 1 and k == 2048 and _radiance_gate4)
        )""").replace(point, """        if m == 1:
            logger.info_once("Radiance gate4 BF16 M8 K2048 N1 dispatch")
""" + point)
    text = text.replace("_RADIANCE_GROUP4 = ", '''_radiance_gate4 = _radiance_group4_getenv("RADIANCE_GATE4") == "1"
_RADIANCE_GROUP4 = ''')
    compile(text, "utils.py", "exec")
    return text


if __name__ == "__main__":
    path = Path(sysconfig.get_path("purelib")) / "vllm/model_executor/layers/utils.py"
    path.write_text(patch(path.read_bytes()))
