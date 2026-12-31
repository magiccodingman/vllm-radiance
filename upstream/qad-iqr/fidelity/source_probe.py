"""Paired 3-bit diagnostic on existing body matrices. No vocabulary or runtime terms."""

import hashlib
import json
from pathlib import Path

import torch
from planes import fwht
from weights import Source

from candidate import Candidate
from device_bound import bound
from refit.fit import SITES, check, gram


def scalar(w, rotate):
    x = fwht(w) if rotate else w.view(-1, 128)
    lo, hi = torch.aminmax(x, dim=1, keepdim=True)
    step = ((hi - lo) / 7).clamp_min(1e-20)
    z = ((x - lo) / step).round().clamp_(0, 7) * step + lo
    return ((fwht(z) / 128) if rotate else z).view_as(w).bfloat16().float()


def cost(x, h):
    return (x * (x @ h)).sum(dtype=torch.float64)


def main():
    bound()
    paths = {
        "INT4": ("/old/IQ3R-plus.rad", "calibration/INT4-full"),
        "BF16": ("/prev/BF16-IQ3R.rad", "/low/calibration/BF16-full"),
    }
    matched = {}
    calibration = hashlib.sha256(
        Path("calibration/inputs/expected.i32").read_bytes()
    ).hexdigest()
    results = {}
    for kind, (rad, root) in paths.items():
        src = Source(kind)
        root = Path(root)
        meta = json.loads((root / "complete.json").read_text())
        check(meta["source"] == kind and meta["input"] == calibration, kind)
        m = Candidate(kind, rad, pilot=True)
        check(
            m.sha == json.loads(Path(rad).with_suffix(".json").read_text())["sha256"],
            rad,
        )
        results[kind] = {"artifact": m.sha, "calibration": calibration, "sites": {}}
        for typ, indices in [
            ("attn_q", [0, 8, 20]),
            ("attn_gate", [1, 16, 35]),
            ("ffn_gate_up", [2, 15, 27]),
            ("ffn_down", [3, 6, 10]),
        ]:
            for i in indices:
                key = f"blk.{i}.{typ}.weight"
                r = m.obj.items[key]
                e = m.obj.enc(r)
                check(
                    matched.setdefault(key, e) == e
                    and "codes=u3" in m.obj.string(r[2]),
                    key,
                )
                # Sample evenly across the full output axis and both halves of gate/up.
                n, k = m.plan[key]["shape"]
                rows = torch.linspace(0, n - 1, 512, device="cuda").round().long()
                target = torch.cat(
                    [src.get(p["tensor"], "cuda") for p in m.plan[key]["pieces"]]
                )[rows].float()
                q = m.read(key).cuda()[rows].float()
                h = torch.from_numpy(
                    gram(
                        root / f"gram.r0.blk.{i}.{typ}.bin",
                        k,
                        meta["layers"][i][SITES[typ]]["sha256"],
                    )
                ).cuda()
                denom = cost(target, h)
                scores = {}
                for arm, v in [
                    ("scalar", scalar(target, False)),
                    ("rotated_scalar", scalar(target, True)),
                    ("iq3r", q),
                ]:
                    err = v - target
                    scores[arm] = [
                        float(err.square().sum() / target.square().sum()),
                        float(cost(err, h) / denom),
                    ]
                results[kind]["sites"][key] = scores
                print(kind, key, scores, flush=True)
                del h
    with Path("evaluation/source-probe.json").open("x") as f:
        json.dump(results, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
