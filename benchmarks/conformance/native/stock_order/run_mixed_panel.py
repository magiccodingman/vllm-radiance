"""Run the maintained natural panel with two concurrent prompt families."""
from pathlib import Path
import sys

from run_natural_panel import capture

if __name__ == "__main__":
    raise SystemExit(capture(Path(sys.argv[1]), sys.argv[2], mixed=True))
