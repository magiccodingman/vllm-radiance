"""Keep both lanes on the same transport and vary only direct reader threads."""

import hashlib
from pathlib import Path
import sys


root = Path(sys.argv[1])
lanes = {name: root / name for name in ("a1", "b1")}
peer = (lanes["b1"] / "candidate.env").read_text()
if peer.count("QWEN4_NCCL_P2P_DISABLE=0\n") != 1 or peer.count('"disk_offload_threads":16') != 1:
    raise ValueError("expected historical peer IPC and 16-thread reader profile")
if peer.count('"disk_offload_queue_depth":16') != 1:
    raise ValueError("expected historical reader queue depth")
(lanes["a1"] / "candidate.env").write_text(peer)
(lanes["b1"] / "candidate.env").write_text(peer.replace('"disk_offload_threads":16', '"disk_offload_threads":2'))
first, second = (lanes[lane] / "compose.yml" for lane in lanes)
first_text = first.read_text()
second_text = second.read_text()
first_volume, = [line for line in first_text.splitlines() if line.strip().startswith("name: ie026-a11-")]
second_volume, = [line for line in second_text.splitlines() if line.strip().startswith("name: ie026-a11-")]
first.write_text(first_text.replace(first_volume, second_volume))
if sys.argv[2:] == ["--reverse"]:
    runner = root / "run.sh"
    source = runner.read_text()
    anchor = 'for lane in a1 b1; do\n  dir="$r/$lane"'
    if source.count(anchor) != 1:
        raise ValueError("unexpected serving execution order anchor")
    runner.write_text(source.replace(anchor, 'for lane in b1 a1; do\n  dir="$r/$lane"'))
for lane in lanes.values():
    manifest = lane / "inputs.sha256"
    paths = [Path(line.split("  ", 1)[1]) for line in manifest.read_text().splitlines()]
    manifest.write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in paths))
