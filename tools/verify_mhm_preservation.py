"""Verify the immutable Matrix Hail Mary import against its Git object manifest."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def verify_history(manifest, git_dir):
    """Check the archive against fetched source Git objects when available."""
    def git(*args):
        return subprocess.check_output(("git", f"--git-dir={git_dir}", *args), text=True)

    base = manifest["common_base"]
    snapshot = manifest["snapshot"]
    history = git("rev-list", "--first-parent", f"{base}..{snapshot}").splitlines()
    cursor = base
    for stage in manifest["stages"]:
        if stage["parent_range"] != cursor or stage["head"] not in history:
            raise ValueError(f"noncontiguous declared MHM stage: {stage['phase']}")
        git("merge-base", "--is-ancestor", cursor, stage["head"])
        cursor = stage["head"]
    if cursor != snapshot:
        raise ValueError("last MHM stage does not identify the preserved snapshot")
    paths = set(git("diff", "--name-only", "-z", "--no-renames", base, snapshot).rstrip("\0").split("\0"))
    declared = {row["source"]: row["blob"] for row in manifest["artifacts"]}
    if paths != declared.keys():
        raise ValueError("preservation manifest does not cover exactly the changed source paths")
    changes = git("log", "--first-parent", "--format=", "--name-status", "--no-renames",
                  f"{base}..{snapshot}").splitlines()
    if any(change.startswith("D\t") for change in changes):
        raise ValueError("research history contains a deletion or rename requiring explicit custody")
    for path, expected in declared.items():
        if git("rev-parse", f"{snapshot}:{path}").strip() != expected:
            raise ValueError(f"manifest source blob differs from pinned history: {path}")
    return len(history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history-git-dir", type=Path,
                        help="Git object directory containing the pinned source MR histories")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "docs/numerical-assurance/mhm-preservation.json").read_text())
    records = manifest["artifacts"]
    for field in ("source", "destination"):
        if len({entry[field] for entry in records}) != len(records):
            raise ValueError(f"duplicate artifact {field}")
    for entry in records:
        path = root / entry["destination"]
        payload = path.read_bytes()
        digest = hashlib.sha1(f"blob {len(payload)}\0".encode(), usedforsecurity=False)
        digest.update(payload)
        if digest.hexdigest() != entry["blob"]:
            raise ValueError(f"preserved blob differs from pinned source: {path.relative_to(root)}")
    print(f"MHM preservation verified for {len(records)} artifacts")
    if args.history_git_dir:
        count = verify_history(manifest, args.history_git_dir)
        print(f"MHM source history verified across {count} first-parent commits")


if __name__ == "__main__":
    main()
