"""Build an interactive registry from controls already sealed by an archived run."""

import argparse
import hashlib
import json
from pathlib import Path

from run_resident_panels import WAVES


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(root, source, name, number, archive, inventory):
    prior = source / "observer" / f"panel-{number}"
    staged = root / "profiles" / name
    markers = {}
    for path, expected in inventory.items():
        if path.parent != prior:
            continue
        if path.is_symlink() or digest(path) != expected:
            raise ValueError(f"archived marker changed: {path.name}")
        markers[path.name] = expected
    if "packet-prepare" not in markers:
        raise ValueError("input seal lacks the prepare marker")
    staged.mkdir(parents=True)
    for key, expected in markers.items():
        data = (prior / key).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"archived marker changed during staging: {key}")
        (staged / key).write_bytes(data)
    return {
        "controls": str(staged),
        "archive": str(archive),
        "markers": markers,
        "wires": {f"{wave}.json": digest(archive / f"{wave}.json") for wave in WAVES},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("limit", choices=(4, 8, 16), type=int)
    parser.add_argument("--profile", nargs=3, action="append", required=True,
                        metavar=("NAME", "SOURCE_PANEL", "FROZEN_ARCHIVE"))
    args = parser.parse_args()
    root, source = args.root.resolve(), args.source.resolve()
    if root == source or (root / "registry.json").exists():
        raise ValueError("stage into a fresh admitted session")
    inventory = {}
    for row in (source / "target/inputs.sha256").read_text().splitlines():
        value, path = row.split(maxsplit=1)
        inventory[Path(path)] = value
    profiles = {}
    for name, number, archive in args.profile:
        if not name.isascii() or not name.replace("-", "").isalnum() or name in profiles:
            raise ValueError("invalid or duplicate profile name")
        profiles[name] = prepare(root, source, name, int(number), Path(archive).resolve(), inventory)
    registry = root / "registry.json"
    with registry.open("x") as output:
        json.dump({"version": 1, "limit": args.limit, "profiles": profiles,
                   "launch_sha256": digest(root / "target/launch.sh")}, output, sort_keys=True)
    print(digest(registry))


if __name__ == "__main__":
    main()
