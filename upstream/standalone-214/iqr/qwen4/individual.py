import json
from pathlib import Path

import numpy as np

from score import expert, gram, matrix, rel

if not __debug__:
    raise RuntimeError("This screen requires assertions")


def compare():
    rows = json.loads(Path("scores.json").read_text())
    for l, e in sorted({(r["layer"], r["expert"]) for r in rows}):
        h = (
            np.fromfile(
                f"individual/gram.r{e // 128}.blk.{l}.ffn_down_exps.{e}.bin",
                "<f4",
                offset=32,
            )
            .reshape(512, 512)
            .astype("d")
        )

        def error(a, t, h=h):
            d = a - t
            return float(np.sqrt(np.sum((d @ h) * d) / np.sum((t @ h) * t)))

        G = gram(l, "gate_up", 2048)
        rng = np.random.default_rng(l * 256 + e)
        x = (
            rng.standard_normal((384, 2048))
            @ np.linalg.cholesky(G / (2 * 4450416) + np.eye(2048) * 1e-9).T
        ).astype("f")

        def original(kind, l=l, e=e):
            return [
                matrix(f"inputs/{l}-{e}-{kind}-{p}", k)
                for p, k in [("gate_up", 2048), ("down", 512)]
            ]

        bf = original("bf")
        ref = expert(x, *bf)
        for kind in ["bf", "qad", "ptq"]:
            a, b = original(kind)
            src = expert(x, a, b)
            for fmt in ["u4-1.12", "w4nl-0"]:
                f = f"{l}-{e}-{kind}-down-{fmt}"
                pooled = matrix("decoded/" + f, 512)
                own = matrix("exact/" + f, 512)
                for r in rows:
                    if (r["layer"], r["expert"], r["kind"], r["down"]) != (
                        l,
                        e,
                        kind,
                        fmt,
                    ):
                        continue
                    gate = matrix(f"decoded/{l}-{e}-{kind}-gate_up-{r['gate']}", 2048)
                    pred = expert(x, gate, own)
                    r.update(
                        pooled_on_own=error(pooled, b),
                        individual_on_own=error(own, b),
                        individual_bf=error(own, bf[1]),
                        extra_own=rel(pred, src),
                        total_own=rel(pred, ref),
                    )
    assert len(rows) == 288 and all("extra_own" in r for r in rows)
    Path("panel.json").write_text(json.dumps(rows, indent=1, allow_nan=False))


if __name__ == "__main__":
    compare()
