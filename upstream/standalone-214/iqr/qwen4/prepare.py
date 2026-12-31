import hashlib
import json
from pathlib import Path

import numpy as np

from get import CASES

if not __debug__:
    raise RuntimeError("This screen requires assertions")
base = "Qwen4-35B-A3B"
kinds = {"bf": base, "qad": base + "-FP4-Local", "ptq": base + "-NVFP4"}
codes = np.array(
    [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype="f"
)


def fp4(p, e, proj, n, k):
    stem = f"{e}.{proj}_proj.weight"

    def read(suffix, dtype):
        return np.fromfile(p / (stem + suffix), dtype)

    v = read("", np.uint8).reshape(n, k // 2)
    scale = read("_scale", np.uint8).reshape(n, k // 16)
    assert scale.max() < 127
    a = scale // 8
    b = scale % 8
    s = np.where(a == 0, b / 512, (8 + b) / 8 * np.exp2(a.astype(float) - 7)).astype(
        "f"
    )
    t = read("_scale_2", "<f4")
    assert t.shape == (1,) and 0 < t[0] < 1
    packed = np.stack([v & 15, v >> 4], -1).reshape(n, k // 16, 16)
    return (codes[packed] * s[:, :, None] * t).reshape(n, k)


def read(kind, layer, e):
    p = Path(kinds[kind]) / f"{layer}-{e}"
    for k, (shape, dtype, h) in json.loads((p / "info.json").read_text()).items():
        assert hashlib.sha256((p / k).read_bytes()).hexdigest() == h
    if kind == "bf":
        return [
            (
                (np.fromfile(p / (proj + "_proj"), "<u2").astype("<u4") << 16).view(
                    "<f4"
                )
            ).reshape(-1, k)
            for proj, k in [("gate_up", 2048), ("down", 512)]
        ]
    return [
        np.vstack([fp4(p, e, s, 512, 2048) for s in ("gate", "up")]),
        fp4(p, e, "down", 2048, 512),
    ]


if __name__ == "__main__":
    with open("tasks", "w") as f:
        for l, e in CASES:
            control = read("bf", l, e)
            for kind in kinds:
                for ix, (a, b) in enumerate(zip(read(kind, l, e), control)):
                    p = ["gate_up", "down"][ix]
                    tag = f"{l}-{e}-{kind}-{p}"
                    path = "inputs/" + tag
                    assert np.isfinite(a).all()
                    a.tofile(path)
                    print(tag, np.linalg.norm(a - b) / np.linalg.norm(b))
                    for fmt, gains in (
                        [("u4", [1.12, 1.06, 1.18]), ("u3", [1.08])]
                        if ix == 0
                        else [("w4nl", [0]), ("u4", [1.12])]
                    ):
                        for gain in gains:
                            print(
                                path,
                                f"blk.{l}.ffn_{p}_exps.{e}.weight",
                                f"decoded/{tag}-{fmt}-{gain}",
                                fmt,
                                gain,
                                file=f,
                            )
