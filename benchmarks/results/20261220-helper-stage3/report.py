"""Reduce an isolated stage 3 session to portable timing and identity evidence."""
import hashlib
import json
from pathlib import Path
import sys


def summarize(path):
    rec = json.loads(path.read_text())
    result = {k: v for k, v in rec.items() if k not in ("requests", "server_metric_deltas")}
    deltas = rec["server_metric_deltas"] or {}
    result["metrics"] = {k: v for k, v in deltas.items() if "_bucket{" not in k or v}
    result["requests"] = [
        {k: v for k, v in row.items() if k != "chunks"} for row in rec["requests"]
    ]
    result["raw_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def session(root):
    d = root / "draft"
    cfg = json.loads((d / "compose.json").read_text())["services"]["qwen4"]
    env = {k: v for k, v in cfg["environment"].items()
           if k.startswith(("IQR_", "NCCL_", "RADIANCE_", "HSA_", "VLLM_"))}
    start, *events = [line.split() for line in (root / "session-timing.tsv").read_text().splitlines()]
    return dict(
        session=root.name, image=cfg["image"], command=cfg["command"], flags=env,
        status=int((root / "exit-status.txt").read_text()),
        seconds={label: round(float(t) - float(start[0]), 2) for t, label in events},
        restored_stream=json.loads((root / "restored-stream.json").read_text())["done"],
        short=[json.loads(s) for s in (d / "short.rows").read_text().splitlines()],
        capacity=[summarize(p) for p in sorted(d.glob("cap-*.json"))],
    )


if __name__ == "__main__":
    print(json.dumps(session(Path(sys.argv[1])), indent=2))
