"""Extend the host Docker default seccomp profile for the Engram reader."""
import argparse
import json
from pathlib import Path

SYSCALLS = {"io_uring_setup", "io_uring_enter", "io_uring_register"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("docker_default", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    profile = json.loads(args.docker_default.read_text())
    if profile["defaultAction"] != "SCMP_ACT_ERRNO":
        parser.error("expected Docker's default-deny seccomp profile")
    if any(SYSCALLS.intersection(rule["names"]) for rule in profile["syscalls"]):
        parser.error("the supplied profile already has io_uring rules; review it directly")
    profile["syscalls"].append({
        "names": sorted(SYSCALLS),
        "action": "SCMP_ACT_ALLOW",
        "args": [],
    })
    with args.output.open("x") as output:
        json.dump(profile, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
