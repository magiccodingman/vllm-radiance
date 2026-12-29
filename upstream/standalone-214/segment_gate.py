"""Reuse the full score gate at long-attention and KV page transitions."""
import asyncio
import sys
from pathlib import Path

import boundary

LENGTHS = (4083, 4095, 4096, 4097, 8185, 8192, 16379, 32769)

if __name__ == "__main__":
    if len(sys.argv) == 1:
        asyncio.run(boundary.run(LENGTHS))
    elif len(sys.argv) == 3:
        failures = boundary.compare(list(map(Path, sys.argv[1:])), LENGTHS)
        if failures:
            raise SystemExit(f"segment score failures {failures}")
        print("32 paired segment traces matched")
    else:
        raise SystemExit("expected no arguments or target and draft capture files")
