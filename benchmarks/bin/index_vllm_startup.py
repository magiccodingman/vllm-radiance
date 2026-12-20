#!/usr/bin/env python3
"""Summarize pinned vLLM startup log timings without double-counting ranks."""

import argparse
import hashlib
import json
import re
from pathlib import Path

RANK = re.compile(r"Worker_TP(\d+)\b")
LOAD = re.compile(r"Model loading took ([\d.]+) GiB memory and ([\d.]+) seconds")
CAPTURE = re.compile(r"Graph capturing finished in ([\d.]+) secs, took ([\d.]+) GiB")
ENGINE = re.compile(r"init engine .* took ([\d.]+) s \(compilation: ([\d.]+) s\)")


def startup_index(blob):
    ranks, engine = {}, []
    for line in blob.decode(errors="replace").splitlines():
        rank = RANK.search(line)
        if rank and (match := LOAD.search(line)):
            ranks.setdefault(rank[1], {}).setdefault("load", []).append(
                {"memory_gib": float(match[1]), "elapsed_s": float(match[2])}
            )
        if rank and (match := CAPTURE.search(line)):
            ranks.setdefault(rank[1], {}).setdefault("capture", []).append(
                {"elapsed_s": float(match[1]), "memory_gib": float(match[2])}
            )
        if match := ENGINE.search(line):
            engine.append({"elapsed_s": float(match[1]), "compile_s_included": float(match[2])})
    return {
        "log_sha256": hashlib.sha256(blob).hexdigest(),
        "rank_events": ranks,
        "engine_events": engine,
        "limitation": "Missing entries are unobserved; rank timings overlap and engine initialization includes compilation.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server_log", type=Path)
    args = parser.parse_args()
    print(json.dumps(startup_index(args.server_log.read_bytes()), indent=2))


if __name__ == "__main__":
    main()
