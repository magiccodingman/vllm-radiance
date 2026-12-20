"""Check archived dense capture receipts before admitting a panel for offline replay."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path

from replay_dense_qkvz_frames import frames


def load(path):
    if not path.is_file() or path.is_symlink() or not 0 < path.stat().st_size <= 65536:
        raise ValueError(f"missing, empty or invalid receipt: {path.name}")
    return json.loads(path.read_bytes())


def frozen_fidelity(root, frozen):
    if frozen.resolve() == root.resolve():
        raise ValueError("capture is its own reference")
    boundaries = [dict(rank=r, stem=s, equal_frozen_records=n)
                  for r in (0, 1) for s,n in (("mixed-boundary",1680), ("attention-family-layer2",66))]
    expected = dict(frozen=frozen.name, boundaries=boundaries,
                    full_wires_identical=6, dense_receipts_identical=12)
    if load(root / "dense-fidelity.json") != expected:
        raise ValueError("frozen reference, boundary coverage, wire or dense count differs")
    for item in boundaries:
        name = f"{item['stem']}-rank-{item['rank']}.jsonl"
        with (root/"observations"/name).open() as candidate, (frozen/"observations"/name).open() as reference:
            count = 0
            for left,right in zip(candidate, reference, strict=True):
                a,b = json.loads(left),json.loads(right)
                if not b or any(k not in a or a[k] != v for k,v in b.items()):
                    raise ValueError(f"frozen record differs in {name} at {count}")
                count += 1
            if count != item["equal_frozen_records"]:
                raise ValueError(f"partial frozen record count in {name}")
    names = [Path("observations") / f"layer2-attention-dense-live-rank{r}-{w}.json"
             for r in (0,1) for w in range(6)]
    names += [Path(lane)/f"{w}.json" for lane in ("solo","grouped") for w in range(3)]
    for name in names:
        if load(root/name) != load(frozen/name):
            raise ValueError(f"frozen payload differs in {name}")


def resource_check(root):
    if (root/"watchdog-stop").exists() or (root/"fault.txt").read_bytes():
        raise ValueError("watchdog stop or fault receipt")
    streak = samples = 0
    last = None
    for line in (root/"host-watch.tsv").read_text().splitlines():
        stamp, memory, pressure = line.split()
        time = datetime.fromisoformat(stamp)
        memory, pressure = int(memory), float(pressure)
        if (not math.isfinite(pressure) or not 0 <= pressure <= 100 or memory <= 0
                or (last is not None and time < last)):
            raise ValueError("invalid resource sample")
        last = time
        streak = streak + 1 if memory < 8*1024*1024 or pressure >= 20 else 0
        samples += 1
        if streak >= 3:
            raise ValueError("archived watchdog threshold crossed")
    if samples < 2:
        raise ValueError("insufficient resource samples")


def restore_check(root):
    s = load(root / "restored-stream.json")
    if (s["done"] is not True or type(s["finish_events"]) is not int or s["finish_events"] != 1 or type(s["chunks"]) is not int
            or type(s["content_chunks"]) is not int or not 1 <= s["content_chunks"] <= s["chunks"]):
        raise ValueError("incomplete restoration stream smoke")


def workload_check(root):
    if (root/"exit-status.txt").read_text().strip() != "0":
        raise ValueError("nonzero process status")


def custody_check(root):
    native = frames(root)
    actual = {str(r):[f[3] for f in cases] for r,(_,cases) in native.items()}
    if actual != load(root/"capture-full-packed-custody.json"):
        raise ValueError("packed custody receipt differs from verified native frames")


HISTORICAL_BASELINES = {
    "ie026-a12-dense-layer2-attention-candidate-hgt7SqIf",
    "ie026-a12-dense-layer2-qkvz-admission-LQHB5qbf",
    "ie026-a12-dense-layer2-qkvz-capture-retry-8UQmzgyp",
    "ie026-a12-dense-layer2-qkvz-capture-uma9gnxU",
}


def peer_history(root):
    for rank in (0, 1):
        record = load(root/"observations"/f"dense-mixed-peer-rank-{rank}.json")
        expected = dict(rank=rank, rows=2168, peer_positions=[[128,129,130,131]]*3,
                        peer_ids=[18473,3150,4701,22])
        # JSON encoding also distinguishes booleans and floats from integer IDs.
        if json.dumps(record, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError(f"M2168 peer position axes or token IDs differ on rank {rank}")


def disposition(root, frozen, *, peer_mode="required"):
    checks = {}
    for key, fn in (("process_exit", workload_check), ("frozen_fidelity", lambda r: frozen_fidelity(r,frozen)),
                    ("resource_watch",resource_check), ("restored_stream",restore_check), ("tensor_custody",custody_check)):
        try:
            fn(root)
            checks[key] = {"passed": True}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            checks[key] = {"passed":False,"reason":str(exc)}
    if peer_mode == "historical" and root.name in HISTORICAL_BASELINES and not any(
            (root/"observations").glob("dense-mixed-peer-rank-*.json")):
        checks["peer_history"] = {"passed":False, "reason":"historical pre-instrumentation archive"}
    else:
        try:
            if peer_mode != "required":
                raise ValueError("historical mode is restricted to named pre-instrumentation archives")
            peer_history(root)
            checks["peer_history"] = {"passed":True}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            checks["peer_history"] = {"passed":False,"reason":str(exc)}
    return dict(peer_mode=peer_mode, checks=checks,
                eligible_for_offline_replay=all(x["passed"] for x in checks.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("frozen", type=Path)
    p.add_argument("--peer-mode", choices=("required","historical"), default="required")
    args = p.parse_args()
    results = disposition(args.capture,args.frozen,peer_mode=args.peer_mode)
    print(json.dumps(results,indent=2))
    raise SystemExit(0 if results["eligible_for_offline_replay"] else 1)
