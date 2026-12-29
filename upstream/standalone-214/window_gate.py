"""Reuse the full score gate at sliding-window rebases and short segments."""
import asyncio
import sys
from pathlib import Path

import boundary

LENGTHS = (123, 127, 128, 129, 2042, 2048, 2170, 2303)

if __name__ == "__main__":
    if len(sys.argv) == 1:
        asyncio.run(boundary.run(LENGTHS))
    elif len(sys.argv) == 3:
        failures = boundary.compare(list(map(Path, sys.argv[1:])), LENGTHS)
        if failures:
            raise SystemExit(f"window score failures {failures}")
        print("32 paired window traces matched")
    else:
        raise SystemExit("expected no arguments or target and draft capture files")
