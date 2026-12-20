"""Run up to four sealed verifier brackets inside a guarded eager TP2 lease."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import Request, urlopen


ENDPOINT = "http://127.0.0.1:18746"
MODEL = "qwen4-fp8-control"
IDLE_METRICS = {
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:kv_cache_usage_perc",
}
WAVES = ("off-before", "on", "off-after")


@contextmanager
def stage(log, panel, name):
    start = time.monotonic_ns()
    completed = False
    try:
        yield
        completed = True
    finally:
        log.write(json.dumps({
            "panel": panel, "stage": name, "start_ns": start,
            "end_ns": time.monotonic_ns(), "completed": completed,
        }, sort_keys=True) + "\n")
        log.flush()


def check_idle_metrics(body):
    observed = set()
    for line in body.splitlines():
        if not line or line.startswith("#"):
            continue
        metric, value = line.split(maxsplit=1)
        name = metric.partition("{")[0]
        if name in IDLE_METRICS:
            if float(value) != 0:
                raise ValueError(f"resident panel endpoint is not quiescent: {name}")
            observed.add(name)
    if observed != IDLE_METRICS:
        raise ValueError("missing resident panel idle metrics")


def require_idle():
    with urlopen(ENDPOINT + "/metrics", timeout=4) as response:
        check_idle_metrics(response.read().decode())


def tick():
    payload = {"model": MODEL, "prompt": "Drain diagnostic packet snapshots.",
               "max_tokens": 1, "temperature": 0}
    request = Request(ENDPOINT + "/v1/completions", json.dumps(payload).encode(),
                      {"Content-Type": "application/json"})
    with urlopen(request, timeout=45) as response:
        result = json.load(response)
    if result["model"] != MODEL or result["usage"]["completion_tokens"] != 1:
        raise ValueError("invalid resident observer control completion")
    return result


def verify_ack(observer, number):
    for rank in (0, 1):
        data = json.loads((observer / f"resident-rank-{rank}.json").read_text())
        if data != {"panel": number, "rank": rank, "graph_mode": "NONE"}:
            raise ValueError(f"wrong resident panel/rank acknowledgment: {data}")


def require_prepared_panel(root, number):
    observer = root / "observer" / f"panel-{number}"
    if not (observer / "packet-prepare").is_file():
        raise ValueError(f"resident panel {number} lacks its sealed preparation marker")
    for marker in ("packet-enabled", "packet-drain"):
        if (observer / marker).exists():
            raise ValueError(f"resident panel {number} has stale lifecycle marker {marker}")
    # The worker rejects all preexisting JSON as capture evidence.
    stale = next((path for path in observer.iterdir() if path.suffix == ".json"), None)
    if stale is not None:
        raise ValueError(f"resident panel {number} has stale evidence {stale.name}")
    if (root / f"panel-{number}").exists():
        raise ValueError(f"resident panel {number} already has an output directory")


def preflight(root, panel_count):
    if not 1 <= panel_count <= 4:
        raise ValueError("resident session requires one to four sealed panels")
    if (root / "observer" / "resident-panel").exists():
        raise ValueError("resident session already started")
    for number in range(1, panel_count + 1):
        require_prepared_panel(root, number)


def run_panel(root, number, predecessor, log, *, retain_rejected_on_sha256=None,
              diagnostic_on=False, holdout_tasks=()):
    """Execute and drain one already-admitted, frozen bracket."""
    require_prepared_panel(root, number)
    holdout = predecessor is None
    control = root / "observer"
    identity = control / "resident-panel"
    observer = control / f"panel-{number}"
    if holdout and {path.name for path in observer.iterdir()} != {"packet-prepare", "target-positional-wire"}:
        raise ValueError("stock holdout requires a fresh observer with only packet and positional markers")
    panel = root / f"panel-{number}"
    panel.mkdir(exist_ok=False)
    (panel / "observer").symlink_to(observer, target_is_directory=True)
    (panel / "target").symlink_to(root / "target", target_is_directory=True)
    (panel / "observer-key").symlink_to(root / "observer-key")
    with stage(log, number, "transition"):
        require_idle()
        pending = control / "resident-panel.pending"
        with pending.open("x") as stream:
            stream.write(f"{number}\n")
        pending.replace(identity)
        tick()
        require_idle()
        verify_ack(observer, number)
    retained_rejection = False
    observed_on = None
    for wave in WAVES:
        marker = observer / "packet-enabled"
        with stage(log, number, wave):
            require_idle()
            if wave == "on":
                marker.touch(exist_ok=False)
            try:
                subprocess.run(
                    [sys.executable, root / "gate/check_qwen4_packaged_stock_mtp.py",
                     panel, "--stock-peers", "--admission-dir", root / "admission",
                     *(["--holdout-peer-pair"] if holdout else []),
                     *(["--holdout-tasks", *holdout_tasks] if holdout_tasks else [])],
                    check=True, timeout=300,
                )
            finally:
                marker.unlink(missing_ok=True)
            current = panel / f"{wave}.json"
            (panel / "stock-peer-wire.json").rename(current)
            if (observer / "target-positional-wire").is_file():
                (panel / "stock-peer-positions.json").rename(panel / f"{wave}-positions.json")
            observed = current.read_bytes()
            if holdout:
                if wave == "off-after":
                    before, after = (json.loads((panel / f"{name}.json").read_text())
                                     for name in ("off-before", "off-after"))
                    before_fields, after_fields = (
                        {wave: entry["fields"] for wave, entry in report["cases"].items()}
                        for report in (before, after)
                    )
                    if (before_fields != after_fields
                            or (panel / "off-before-positions.json").read_bytes()
                            != (panel / "off-after-positions.json").read_bytes()):
                        raise ValueError("stock holdout observer-off wires changed across the bracket")
                continue
            if wave == "on" and diagnostic_on:
                observed_on = sha256(observed).hexdigest()
                continue
            if observed != (predecessor / current.name).read_bytes():
                if (wave != "on" or retain_rejected_on_sha256 is None
                        or sha256(observed).hexdigest() != retain_rejected_on_sha256):
                    raise ValueError(f"resident panel {number} changed its frozen {wave} wire")
                retained_rejection = True
    with stage(log, number, "drain"):
        require_idle()
        (observer / "packet-drain").touch(exist_ok=False)
        result = tick()
        (panel / "drain-response.json").write_text(json.dumps(result) + "\n")
        require_idle()
        for rank in (0, 1):
            if not (observer / f"packet-rank-{rank}-step-000.json").is_file():
                raise ValueError(f"resident panel {number} did not drain rank {rank}")
    if diagnostic_on:
        (panel / "diagnostic-on.sha256").write_text(observed_on + "\n")
        raise ValueError(f"resident panel {number} completed a diagnostic-only on wave")
    if retained_rejection:
        (panel / "rejected-on-retained.sha256").write_text(retain_rejected_on_sha256 + "\n")
        raise ValueError(f"resident panel {number} changed its frozen on wire; diagnostic drain retained")
    return panel


def run(root, predecessors, log, *, retain_rejected_on_sha256=None,
              diagnostic_on=False, holdout_tasks=()):
    preflight(root, len(predecessors))
    for number, predecessor in enumerate(predecessors, start=1):
        run_panel(root, number, predecessor, log, retain_rejected_on_sha256=(
            retain_rejected_on_sha256 if number == len(predecessors) else None
        ), diagnostic_on=diagnostic_on and number == len(predecessors), holdout_tasks=holdout_tasks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("predecessor", type=Path, nargs="?")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--second-predecessor", type=Path)
    mode.add_argument("--single-panel", action="store_true")
    mode.add_argument("--stock-holdout", action="store_true")
    parser.add_argument("--extra-predecessor", type=Path, action="append", default=[])
    retention = parser.add_mutually_exclusive_group()
    retention.add_argument("--diagnostic-on", action="store_true",
                           help="retain the final intervention on wave, then fail closed")
    retention.add_argument("--retain-rejected-on-sha256",
                        help="drain a pinned rejected on response on the final panel, then fail")
    parser.add_argument("--preflight-only", action="store_true",
                        help="check all prepared panel directories without opening an endpoint")
    parser.add_argument("--holdout-tasks", nargs=2, metavar=("FIRST", "SECOND"),
                        help="Select two existing answer holdouts for the fresh stock bracket")
    args = parser.parse_args()
    if args.holdout_tasks and not args.stock_holdout:
        parser.error("holdout tasks require --stock-holdout")
    digest = args.retain_rejected_on_sha256
    if digest is not None and (len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)):
        parser.error("expected an exact rejected on response SHA-256")

    if (args.single_panel and args.extra_predecessor) or len(args.extra_predecessor) > 2:
        parser.error("additional predecessors require a session with two to four panels")
    if args.stock_holdout:
        if args.predecessor or args.extra_predecessor or args.diagnostic_on or digest:
            parser.error("stock holdout takes no frozen predecessor or intervention")
        predecessors = (None,)
    else:
        if args.predecessor is None:
            parser.error("a frozen predecessor is required")
        first = args.predecessor.resolve()
        second = args.second_predecessor.resolve() if args.second_predecessor else first
        predecessors = (first,) if args.single_panel else (
            first, second, *(path.resolve() for path in args.extra_predecessor),
        )
    root = args.root.resolve()
    preflight(root, len(predecessors))
    if args.preflight_only:
        return
    with (root / "panel-timing.jsonl").open("x") as log:
        run(root, predecessors, log, retain_rejected_on_sha256=digest,
            diagnostic_on=args.diagnostic_on, holdout_tasks=args.holdout_tasks or ())


if __name__ == "__main__":
    main()
