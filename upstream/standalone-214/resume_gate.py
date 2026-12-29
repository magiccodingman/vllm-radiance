"""Check both sides of the 64-row prefill change on returning Muse prompts."""

import asyncio
import sys
from pathlib import Path

import boundary

LENGTHS = (1038, 1088, 1089, 2049, 2112, 2113, 4159, 7209, 9230, 9277)

if __name__ == "__main__":
    if len(sys.argv) == 1:
        asyncio.run(boundary.run(LENGTHS))
    elif len(sys.argv) == 3:
        failures = boundary.compare(list(map(Path, sys.argv[1:])), LENGTHS)
        if failures:
            raise SystemExit(f"resume score failures {failures}")
        print(f"{4 * len(LENGTHS)} paired resume traces matched")
    else:
        raise SystemExit("expected no arguments or two capture files")
