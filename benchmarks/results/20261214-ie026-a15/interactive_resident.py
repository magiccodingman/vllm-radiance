"""Serve synchronous panel submissions inside one outer guarded resident lease."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from subprocess import SubprocessError
import sys
from time import monotonic_ns

from run_resident_panels import WAVES, require_idle, run_panel


SAFE_NAME = re.compile(r"[a-z][a-z0-9-]{0,100}\Z")
HEX = re.compile(r"[0-9a-f]{64}\Z")
MAX_COMMAND_BYTES = 4096


def checked_bytes(path, digest):
    if not HEX.fullmatch(digest) or path.is_symlink() or not path.is_file():
        raise ValueError(f"invalid sealed input: {path.name}")
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"sealed input changed: {path.name}")
    return data


def stage_profile(root, number, profile):
    controls = Path(profile["controls"])
    archive = Path(profile["archive"])
    names = profile["markers"]
    if "packet-prepare" not in names or {"packet-enabled", "packet-drain"}.intersection(names):
        raise ValueError("profile must contain only inactive controls")
    if len(names) > 256 or any(not SAFE_NAME.fullmatch(name) for name in names):
        raise ValueError("invalid observer control inventory")
    marker_data = {name: checked_bytes(controls / name, digest)
                   for name, digest in names.items()}
    if sum(map(len, marker_data.values())) > 65536:
        raise ValueError("observer controls exceed staging budget")
    expected = root / "expected" / f"panel-{number}"
    expected.mkdir(parents=True)
    for wave in WAVES:
        name = f"{wave}.json"
        (expected / name).write_bytes(checked_bytes(archive / name, profile["wires"][name]))
    observer = root / "observer" / f"panel-{number}"
    observer.mkdir()
    for name, data in marker_data.items():
        (observer / name).write_bytes(data)
    return expected


def emit(sink, **record):
    print(json.dumps(record, sort_keys=True), file=sink, flush=True)


def serve(root, registry, source, sink, log):
    if registry["version"] != 1 or registry["limit"] not in (4, 8, 16):
        raise ValueError("incompatible resident registry")
    profile_ids = registry["profiles"]
    installed = checked_bytes(root / "target" / "launch.sh", registry["launch_sha256"])
    if not installed or (root / "observer" / "resident-panel").exists():
        raise ValueError("resident session was already used or launch is missing")
    require_idle()
    count = 0
    emit(sink, status="ready", limit=registry["limit"])
    while True:
        requested = source.readline(MAX_COMMAND_BYTES + 1)
        if not requested:
            return
        received_ns = monotonic_ns()
        try:
            if len(requested) > MAX_COMMAND_BYTES or not requested.endswith("\n"):
                raise ValueError("unbounded or incomplete command")
            command = json.loads(requested)
            if command == {"op": "close", "version": 1}:
                emit(sink, status="closed", panels=count)
                return
            if (set(command) != {"op", "version", "profile"} or command["version"] != 1
                    or command["op"] != "panel" or command["profile"] not in profile_ids):
                raise ValueError("unknown or incompatible panel submission")
            if count >= registry["limit"]:
                raise ValueError("resident session panel limit exhausted")
            if (root / "watchdog-stop").exists():
                raise ValueError("research session revoked")
            require_idle()
            count += 1
            profile = command["profile"]
            expected = stage_profile(root, count, profile_ids[profile])
            panel = run_panel(root, count, expected, log)
            receipt = dict(status="drained", panel=count, profile=profile,
                           received_ns=received_ns, completed_ns=monotonic_ns(),
                           evidence=panel.name, wire_gate="exact")
            with (panel / "interactive-receipt.json").open("x") as stream:
                emit(stream, **receipt)
            emit(sink, **receipt)
        except (KeyError, OSError, SubprocessError, TypeError, ValueError) as exc:
            emit(sink, status="rejected", detail=str(exc))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("registry", type=Path)
    parser.add_argument("registry_sha256")
    args = parser.parse_args()
    registry = json.loads(checked_bytes(args.registry, args.registry_sha256))
    with (args.root / "panel-timing.jsonl").open("x") as log:
        serve(args.root.resolve(), registry, sys.stdin, sys.stdout, log)


if __name__ == "__main__":
    main()
