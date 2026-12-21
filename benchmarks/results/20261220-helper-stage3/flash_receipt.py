"""Preserve placement evidence for one successful reference-engine lease."""
import hashlib
import json
from pathlib import Path
import sys

from report import session


def receipt(root):
    result = session(root)
    d = root / "draft"
    assert result["status"] == 0 and result["restored_stream"]
    lines = (d / "final.log").read_text().splitlines()
    config = (d / "config.yaml").read_text()
    result.update(
        config=config,
        placement=list(dict.fromkeys(line.strip() for line in lines if any(
            word in line for word in (
                "weights by tier", "--expert-profile:", "pins ", "prefill stager:",
                "mover:", "heat engine:", "experts-from-host:", "experts-from-disk:",
                "read from SSD", "SSD reads", "read from disk", "disk reads",
                "checkpoint slots: auto", "container on disk", "file tier:", "chunk geometry:",
            )))),
        raw_log_sha256=hashlib.sha256((d / "final.log").read_bytes()).hexdigest(),
    )
    assert len(result["short"]) == 8
    return result


if __name__ == "__main__":
    print(json.dumps(receipt(Path(sys.argv[1])), indent=2))
