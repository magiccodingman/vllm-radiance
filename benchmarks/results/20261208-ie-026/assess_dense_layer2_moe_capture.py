"""Authenticate the passive layer-2 MoE capture against its sealed correction trajectory."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path

BASELINE = "6cb6f5ad0e4fbcded67869fce5629d2603acc3a08566d488a683501509b9bc4e"
ROWS = (2164, 2164, 2164, 2168, 2292, 2292)


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def verify(run, control):
    a, b = [root / "observations" for root in (run, control)]
    streams = sorted(b.glob("*.jsonl"))
    inventory = "".join(p.name + " " + digest(p) + "\n" for p in streams)
    require(sha256(inventory.encode()).hexdigest() == BASELINE, "baseline inventory changed")
    require(sorted(p.name for p in a.glob("*.jsonl")) == [p.name for p in streams], "capture stream inventory changed")
    for p in streams:
        require(digest(a / p.name) == digest(p), f"trace changed: {p.name}")
    for rank in range(2):
        for wave, rows in enumerate(ROWS):
            name = Path("solo" if wave < 3 else "grouped") / f"{wave % 3}.json"
            require(json.loads((run / name).read_bytes()) == json.loads((control / name).read_bytes()), f"wire {wave} changed")
            for prefix in ("layer2-mlp-hcup-consumer", "dense-qkvz-consumer"):
                p = f"{prefix}-rank{rank}-wave{wave}.json"
                require((a / p).read_bytes() == (b / p).read_bytes(), f"actual consumer changed: {p}")
            for stage, widths in (("router", (2048,256)), ("shared-down_proj", (256,2048))):
                p = f"dense-layer2-{stage}-rank{rank}-wave{wave}.json"
                item = json.loads((a / p).read_bytes())
                require((item["wave"],item["rank"],item["rows"],item["start"],item["stage"]) == (wave,rank,rows,rows-2164,stage), f"capture ownership: {p}")
                for label, width in zip(("input","output"),widths,strict=True):
                    v = item[label]
                    raw = a / f"dense-layer2-{stage}-rank{rank}-case{wave}-{label}.raw"
                    require(v["file"] == raw.name and v["shape"] == [rows,width], f"frame descriptor: {raw.name}")
                    require(raw.stat().st_size == rows*width*2 and digest(raw) == v["sha256"], f"raw bytes: {raw.name}")
    require((run/"exit-status.txt").read_text().strip()=="0" and not (run/"watchdog-stop").exists(), "process or watchdog rejected")
    smoke=json.loads((run/"restored-stream.json").read_bytes())
    require(smoke["done"] and smoke["content_chunks"]>=1 and smoke["finish_events"]==1, "restoration smoke failed")
    return dict(run=run.name,control=control.name,streams=len(streams),native_frames=48,prior_consumer_receipts=24,full_wires=6,geometry=ROWS,control_inventory_sha256=BASELINE,restored_stream=smoke)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "control"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.run,args.control),indent=2))
