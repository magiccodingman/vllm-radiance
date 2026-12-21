#!/usr/bin/env python3
"""Small front door for Radiance maintenance test/qualification selection."""

from __future__ import annotations

import argparse
import os
import sys
import re
import subprocess
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError as exc:
    raise SystemExit(
        "PyYAML is required by the Radiance maintenance CLI. Install with: pip install PyYAML"
    ) from exc


REPO = Path(__file__).resolve().parents[1]
REGISTRY = REPO / ".radiance/tests.yaml"


def load() -> dict[str, Any]:
    data = yaml.safe_load(REGISTRY.read_text())
    if not isinstance(data, dict):
        raise SystemExit(f"{REGISTRY}: invalid registry root")
    return data


def by_id(doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {item["id"]: item for item in doc["tests"]}


def changed_files(base: str | None) -> list[str]:
    """Include branch commits and local edits, including new non-ignored files."""
    if base:
        refs = [f"{base}...HEAD"]
    else:
        env_base = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", "origin/main"],
            cwd=REPO, text=True, capture_output=True
        ).stdout.strip()
        refs = [f"{env_base}...HEAD"] if env_base else ["HEAD~1", "HEAD"]
    commands = [
        ["git", "diff", "--name-only", "--no-renames", "-z", *refs, "--"],
        ["git", "diff", "--name-only", "--no-renames", "-z", "HEAD", "--"],
        ["git", "ls-files", "--others", "--exclude-standard", "-z"],
    ]
    paths: set[str] = set()
    for command in commands:
        proc = subprocess.run(command, cwd=REPO, capture_output=True)
        if proc.returncode:
            raise SystemExit(os.fsdecode(proc.stderr).strip() or f"git failed: {' '.join(command)}")
        paths.update(os.fsdecode(path) for path in proc.stdout.split(b"\0") if path)
    return sorted(paths)


def areas_for_files(doc: dict[str, Any], files: list[str]) -> set[str]:
    areas: set[str] = set()
    for filename in files:
        for mapping in doc.get("change_map", []):
            if re.search(mapping["pattern"], filename):
                areas.update(mapping["areas"])
    return areas


def select_area(doc: dict[str, Any], area: str) -> list[dict[str, Any]]:
    return [test for test in doc["tests"] if area in test.get("areas", [])]


def select_profile(doc: dict[str, Any], profile: str) -> list[dict[str, Any]]:
    index = by_id(doc)
    return [index[test_id] for test_id in doc["profiles"][profile]]


def dedupe(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    result = []
    for item in items:
        if item["id"] not in seen:
            seen.add(item["id"])
            result.append(item)
    return result


def show_plan(items: list[dict[str, Any]]) -> None:
    for item in items:
        auto = "auto" if item.get("automatic") else "manual"
        print(f"- {item['id']} [{item['class']} / {item['hardware']} / {auto}]")
        print(f"    {item['command']}")


def run_auto(items: list[dict[str, Any]], dry_run: bool) -> int:
    # Validate the whole plan before launching even its first CPU command.
    # In particular, quoted YAML "false" is truthy in Python.
    for item in items:
        for flag in ("automatic", "ci"):
            if not isinstance(item.get(flag, False), bool):
                print(f"FAIL {item['id']}: {flag} must be a YAML boolean")
                return 1
        if item.get("automatic") is True and item.get("hardware") != "cpu":
            print(f"FAIL {item['id']}: automatic checks must require cpu hardware")
            return 1
    for item in items:
        if item.get("automatic") is not True:
            print(f"SKIP {item['id']}: requires {item['hardware']}")
            continue
        print(f"{'PLAN' if dry_run else 'RUN '} {item['id']}: {item['command']}")
        if dry_run:
            continue
        result = subprocess.run(item["command"], cwd=REPO, shell=True)
        if result.returncode:
            print(f"FAIL {item['id']} ({result.returncode})")
            return result.returncode or 1
        print(f"PASS {item['id']}")
    return 0


def test_command(args: argparse.Namespace, doc: dict[str, Any]) -> int:
    baseline = select_profile(doc, "pr")
    if args.selector == "pr":
        items = baseline
    elif args.selector == "changed":
        files = changed_files(args.base)
        areas = areas_for_files(doc, files)
        print("Changed files:")
        for path in files:
            print(f"  {path}")
        print("Selected areas:", ", ".join(sorted(areas)) if areas else "(baseline only)")
        items = baseline[:]
        for area in sorted(areas):
            items.extend(select_area(doc, area))
    else:
        items = baseline + select_area(doc, args.selector)

    items = dedupe(items)
    print("Radiance test plan:")
    show_plan(items)
    return run_auto(items, args.dry_run)


def qualify_command(args: argparse.Namespace, doc: dict[str, Any]) -> int:
    items = select_profile(doc, args.profile)
    print(f"Radiance {args.profile} qualification plan:")
    show_plan(items)
    if not args.run_auto:
        print("\nPlan only. Pass --run-auto to execute the automatic CPU subset.")
        return 0
    return run_auto(items, args.dry_run)


def list_command(doc: dict[str, Any]) -> int:
    show_plan(doc["tests"])
    return 0


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] in ("profile", "optimize"):
        command = sys.argv.pop(1)
        if command == "profile":
            import performance
            return performance.main()
        import tune_profile
        return tune_profile.main()
    parser = argparse.ArgumentParser(prog="radiance")
    sub = parser.add_subparsers(dest="command", required=True)

    p_test = sub.add_parser("test", help="run/select automatic tests")
    p_test.add_argument("selector", help="pr, changed, or an area tag")
    p_test.add_argument("--base", help="base ref for changed-file selection")
    p_test.add_argument("--dry-run", action="store_true")

    p_qual = sub.add_parser("qualify", help="print a qualification plan")
    p_qual.add_argument("profile", choices=["upgrade", "release", "qwen4"])
    p_qual.add_argument("--run-auto", action="store_true", help="execute only registry entries marked automatic")
    p_qual.add_argument("--dry-run", action="store_true")

    sub.add_parser("profile", help="resolve measured settings and explain fallback")
    sub.add_parser("optimize", help="rank comparable experimental profiles")
    sub.add_parser("list", help="list all registered tests")

    args = parser.parse_args()
    doc = load()
    if args.command == "test":
        return test_command(args, doc)
    if args.command == "qualify":
        return qualify_command(args, doc)
    return list_command(doc)


if __name__ == "__main__":
    raise SystemExit(main())
