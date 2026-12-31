"""Offline checks for authenticated warm_agents captures and private fleet logs.
Run with the standalone-214 directory on PYTHONPATH. Never launches a server.
"""

import argparse
import json
import re
from pathlib import Path

from warm_scores import summarize, validate_pair

MOVE = re.compile(
    r"Muse fleet KV: rank (\d+) (demoted|promoted) (\d+) bytes, host now (\d+)"
)
BAD = re.compile(
    r"mapping swap failed|remap fence failed|rollback failed|stopped after .*mapping status|copy fence failed|GPU reset",
    re.IGNORECASE,
)


def devices(log):
    rows = re.findall(r"Muse fleet roundtrip: (\S+) card (\d+), 4 cycles passed", log)
    if (
        len(rows) != 2
        or {r[1] for r in rows} != {"0", "1"}
        or len({r[0] for r in rows}) != 1
        or rows[0][0] == "host"
        or re.search(r"\b(FAIL|SKIP|FATAL)\b", log, re.IGNORECASE)
    ):
        raise ValueError("require both device roundtrips on one physical backend")
    return rows[0][0]


def events(log, cap, mode):
    if BAD.search(log):
        raise ValueError("runtime reported migration or device failure")
    if len(re.findall(r"kv_full\s+full\s+13 layers.*?32\.50 KiB", log)) < 2:
        raise ValueError("missing two global G32 plans")
    if len(re.findall(r"kv_sliding.*?158\.44 KiB", log)) < 2:
        raise ValueError("missing two sliding INT8 plans")
    if len(re.findall(r"Muse fleet KV: " + str(cap) + r" MiB host ceiling", log)) < 4:
        raise ValueError("missing per-rank fleet initialization")
    seen = set()
    cycles = set()
    totals = {"demoted": 0, "promoted": 0}
    for line in log.splitlines():
        match = MOVE.search(line)
        if match:
            rank, kind, size, left = match.groups()
            if (
                rank not in ("0", "1")
                or not 0 < int(size) <= cap << 20
                or int(left) > cap << 20
            ):
                raise ValueError("bad move accounting")
            if kind == "demoted":
                seen.add(rank)
            elif rank in seen:
                cycles.add(rank)
            totals[kind] += int(size)
    growth = [
        int(x) for x in re.findall(r"Muse fleet KV: host growth, (\d+) bytes", log)
    ]
    if any(not 0 < x <= cap << 20 for x in growth):
        raise ValueError("bad host growth")
    if mode == "cycle" and cycles != {"0", "1"}:
        raise ValueError("require demotion followed by promotion on both ranks")
    if mode == "growth" and not growth:
        raise ValueError("no denied-grant host growth")
    if mode == "resident" and (growth or sum(totals.values())):
        raise ValueError("unexpected movement on resident control")
    return dict(totals, growth_events=len(growth))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("control", "candidate", "device_log", "control_log", "candidate_log"):
        p.add_argument(arg, type=Path)
    p.add_argument("--clients", type=int, required=True)
    p.add_argument("--turns", type=int, required=True)
    p.add_argument("--cap", type=int, required=True)
    p.add_argument("--mode", choices=("cycle", "growth", "resident"), required=True)
    a = p.parse_args()
    if (
        a.clients <= 0
        or a.turns <= 0
        or not 1 <= a.cap <= 2048
        or a.control.samefile(a.candidate)
    ):
        p.error("require independent, nonempty arms and a valid per-rank limit")
    raw = a.control_log.read_text()
    if "Muse fleet KV:" in raw or BAD.search(raw):
        p.error("invalid control")
    result = {
        "backend": devices(a.device_log.read_text()),
        "events": events(a.candidate_log.read_text(), a.cap, a.mode),
        "first_differences": validate_pair(a.control, a.candidate, a.turns, a.clients),
    }
    for key, path in (("control", a.control), ("candidate", a.candidate)):
        result[key] = summarize(path, a.turns, a.clients)
    print(json.dumps(result, indent=2, allow_nan=False))
    if result["first_differences"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
