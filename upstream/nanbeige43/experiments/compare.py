import sys
import numpy as np
from pathlib import Path


def read(d):
    p = d / "tap"
    for line in (p / "base").read_text().splitlines():
        step, row, m, slot, uid, *ids = map(int, line.split())
        assert m == 1 and slot == -1
        z = np.fromfile(p / f"{step}.bin", "<f4").reshape(m, -1)[row].astype("d")
        assert z.shape == (166144,) and np.isfinite(z).all()
        z -= z.max()
        yield ids, z - np.log(np.exp(z).sum())


for d in sys.argv[2:]:
    kl = []
    eq = 0
    for (ids, u), (inp, v) in zip(read(Path(sys.argv[1])), read(Path(d)), strict=True):
        assert ids == inp
        kl.append(float((np.exp(u) * (u - v)).sum()))
        eq += int(u.argmax() == v.argmax())
    assert len(kl) == 211
    print(d, len(kl), eq, np.mean(kl), np.percentile(kl, 95), max(kl))
