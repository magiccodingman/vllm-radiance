"""Check capture custody, frozen equality and native operand alignment on CPU."""
from hashlib import file_digest
from pathlib import Path
import json
import sys

import torch


def read(root, name, limit):
    path = root / name
    if not 0 < path.stat().st_size <= limit:
        raise ValueError(f"unexpected capture span: {name}")
    with path.open("rb") as digest_file:
        digest = file_digest(digest_file, "sha256").hexdigest()
    return torch.load(path, weights_only=True, map_location="cpu"), digest


def words(value):
    return value.contiguous().view(torch.int16)


def inspect(historical, current):
    cells = []
    for rank in (0, 1):
        wname = f"hc-gemm-weight-rank{rank}.pt"
        before, _ = read(historical, wname, 5 << 20)
        after, digest = read(current, wname, 5 << 20)
        if before.shape != (8192, 256) or not torch.equal(words(before), words(after)):
            raise ValueError("live checkpoint weight changed")
        placement = []
        for offset, m in enumerate((1737, 1738)):
            name = f"hc-gemm-1-device-a-resume-rank{rank}-m{m}.pt"
            before, _ = read(historical, name, 32 << 20)
            after, current_gate_digest = read(current, name, 32 << 20)
            if before["spans"] != [(offset, m)] or after["spans"] != before["spans"]:
                raise ValueError("capture schedule did not reproduce historical ownership")
            frozen = {key: int((words(before[key][offset:]) != words(after[key][offset:])).sum())
                      for key in ("lowrank", "gate")}
            native, native_digest = read(current, name.replace("hc-gemm", "hc-native"), 40 << 20)
            if (native["normalized"].shape != (m, 8192) or native["mixed"].shape != (m, 2048)
                    or any(value.dtype != torch.bfloat16 or not torch.isfinite(value).all()
                           for value in native.values())):
                raise ValueError("native mix operand descriptor changed")
            placement.append(dict(frozen_differences=frozen, gate_capture_sha256=current_gate_digest,
                                  native_capture_sha256=native_digest, captures=(after,native)))
        a,b = placement
        ga, na = a.pop("captures")
        gb, nb = b.pop("captures")
        equal_lowrank = (words(ga["lowrank"]) == words(gb["lowrank"][1:])).all(dim=1)
        equal_norm = (words(na["normalized"]) == words(nb["normalized"][1:])).all(dim=1)
        gate_diff = (words(ga["gate"]) != words(gb["gate"][1:])).any(dim=1)
        mix_diff = (words(na["mixed"]) != words(nb["mixed"][1:])).any(dim=1)
        mixed_word_diff = words(na["mixed"]) != words(nb["mixed"][1:])
        cells.append(dict(rank=rank,weight_capture_sha256=digest,placements=placement,
                          eligible_rows=int((equal_lowrank & equal_norm).sum()),
                          mixed_words_different=int(mixed_word_diff[equal_lowrank & equal_norm].sum()),
                          disputed_rows=torch.where(gate_diff & equal_lowrank & equal_norm)[0].tolist(),
                          mixed_rows_different=torch.where(mix_diff & equal_lowrank & equal_norm)[0].tolist()))
    return cells


if __name__ == "__main__":
    print(json.dumps(inspect(*map(Path, sys.argv[1:])), indent=2))
