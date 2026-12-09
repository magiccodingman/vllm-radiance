"""Summarize focal raw BF16 projection rows without publishing the tensors."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

from assess_layer5 import assess
from assess_integration import load_rows

STAGES = ("projection-input", "projection-local", "projection-return")
LABELS = ("solo-candidate0-trace", "mixed-candidate0-trace")


def diff(solo, mixed):
    if not solo or len(solo) != len(mixed) or len(solo) % 2:
        raise ValueError("invalid paired BF16 bytes")
    left = struct.unpack(f"<{len(solo) // 2}H", solo)
    right = struct.unpack(f"<{len(mixed) // 2}H", mixed)
    mismatches = [(i, f"{a:04x}", f"{b:04x}")
                  for i, (a, b) in enumerate(zip(left, right, strict=True)) if a != b]
    return {"elements": len(left), "different": len(mismatches),
            "first_indices_and_bits": mismatches[:12]}


def summarize(root, rank):
    rows = load_rows(root / f"ie017-gdn-rank{rank}.jsonl")
    result = {}
    for stage in STAGES:
        pair, meta = [], []
        for label in LABELS:
            matches = [r for r in rows if r["label"] == label and r["boundary"] == stage]
            if len(matches) != 1 or matches[0]["dtype"] != "torch.bfloat16":
                raise ValueError(f"missing or ambiguous BF16 {label} {stage} rank {rank}")
            raw = (root / f"layer5-{label}-{stage}-{rank}.bin").read_bytes()
            if sha256(raw).hexdigest() != matches[0]["sha256"]:
                raise ValueError("captured projection hash disagreement")
            pair.append(raw)
            meta.append(matches[0])
        result[stage] = {"diff": diff(*pair), "operands": meta}
    return result


if __name__ == "__main__":
    run, frozen, prior = map(Path, sys.argv[1:])
    report = assess(run, frozen, json.loads(prior.read_text()))
    report["projection"] = {str(rank): summarize(run / "target" / "captures", rank)
                            for rank in range(2)}
    print(json.dumps(report, indent=2))
