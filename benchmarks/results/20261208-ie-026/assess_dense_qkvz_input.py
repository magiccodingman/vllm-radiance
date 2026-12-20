"""Authenticate six native GDN input waves against immutable dense HC focal hashes."""

import argparse
import hashlib
import json
from pathlib import Path

from assess_attention_hc_up_intervention import read_lines

ROWS = (2164, 2164, 2164, 2168, 2292, 2292)
ACTIVE = "d9fc85645d04c8199c72145a4bfd9d9538b62729b371112eb195b517a7f3c058"
BYPASS = "f601563b00ea564a33aa569517982d886efc67bd82bcb2d2a5f4ff9e25b3d174"


def verify_wave(directory, record, rank, wave, expected):
    rows = ROWS[wave]
    offset = rows - 2164
    filename = f"layer2-gdn-rank{rank}-case{wave}-input.raw"
    operand = record["operand"]
    observed = (record["rank"], record["rows"], record["row_shape"], record["dtype"],
                record["focal_start"], operand["shape"], operand["file"])
    if observed != (rank, rows, [2048], "torch.bfloat16", offset, [rows, 2048], filename):
        raise ValueError("input ownership, shape, dtype, or focal offset changed")
    history = record["history"]
    if len(history) != 34:
        raise ValueError("incomplete history")
    path = directory / filename
    if path.stat().st_size != rows * 4096:
        raise ValueError("wrong raw input size")
    packed = hashlib.sha256()
    focal = hashlib.sha256()
    with path.open("rb") as raw:
        packed.update(raw.read(offset * 4096))
        for i, block in enumerate(history):
            start = 64 * i
            stop = min(start + 64, 2164)
            data = raw.read((stop - start) * 4096)
            digest = hashlib.sha256(data)
            if block != {"start": start, "stop": stop, "sha256": digest.hexdigest()}:
                raise ValueError("recorded block does not authenticate raw input")
            packed.update(data)
            focal.update(digest.digest())
    if focal.hexdigest() != expected or packed.hexdigest() != operand["sha256"]:
        raise ValueError("frozen focal or full packed input digest differs")
    return packed.hexdigest()


def assess(root):
    result = {}
    for rank in (0, 1):
        entries = read_lines(root, f"layer2-mixed-gdn-rank-{rank}.jsonl")
        inputs = [r for r in entries if r["stage"] == "input"]
        if len(inputs) != len(ROWS):
            raise ValueError("expected six native GDN input events")
        result[rank] = [verify_wave(root / "observations", r, rank, i,
                                    BYPASS if ROWS[i] == 2168 else ACTIVE)
                        for i, r in enumerate(inputs)]
    if result[0] != result[1]:
        raise ValueError("replicated packed inputs differ between TP ranks")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    print(json.dumps(assess(parser.parse_args().capture)))
