"""Ensure raw QSA capture does not alter the preceding causal panel."""
import json
from pathlib import Path
import sys

a, b = map(Path, sys.argv[1:])
former, current = (json.loads((path/"canonical.json").read_text()) for path in (a,b))
if former != current:
    raise ValueError("QSA snapshot changed the previous canonical treatment receipt")
for layer in (3,7):
    for rank in (0,1):
        name = f"layer{layer}-operands-rank{rank}.jsonl"
        prior, live = ((path/"receipts/canonical"/name).read_bytes() for path in (a,b))
        if prior != live:
            raise ValueError(f"QSA snapshot changed authenticated operand digests at layer {layer}, rank {rank}")
print("Snapshot preserved canonical treatment, prior operand digests, and the frozen wire")
