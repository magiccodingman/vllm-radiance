"""Summarize Muse wave receipts without folding TTFT into decode speed."""

import argparse
import json
import statistics
from pathlib import Path


def measurements(lane, include_partial=False):
    if (lane["session_exit"] and not include_partial) or not lane["lane_finished"] or not lane["restored"]:
        raise ValueError("incomplete lane or session")
    waves = lane["rows"]
    inputs = lane["wave_inputs"]
    for wave, spec in zip(waves, inputs, strict=True):
        shape = [wave[k] for k in ("size", "context", "count")]
        if shape != spec[:3] or spec[3:] != ([] if wave.get("tag") is None else [wave["tag"]]):
            raise ValueError("unexpected wave order or prompt tag")
        n, prompt, output = shape
        rows = wave["rows"]
        if len(rows) != n or any(x["tokens"] != output for x in rows):
            raise ValueError("incomplete generation")
        throughput = n * output / wave["elapsed"]
        if abs(throughput - wave["tps"]) > 1e-5:
            raise ValueError("inconsistent aggregate TPS")
        yield {
            "session_exit": lane["session_exit"], "run": lane["run"], "lane": lane["lane"], "submitted": n,
            "peak": wave["peak"], "input": prompt, "output": output,
            "tag": wave.get("tag"), "wall_tps": round(throughput, 2),
            "ms_per_output": round(1000 / throughput, 3),
            "median_request_decode": round(statistics.median(x["decode_tps"] for x in rows), 2)
            if all(x["decode_tps"] is not None for x in rows) else None,
            "ttft95_s": round(wave["ttft95"], 4),
            "accepted_fraction": round(wave["accepted"] / wave["drafted"], 4)
            if wave["drafted"] else None,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("--run", help="optional full session name")
    parser.add_argument("--include-partial", action="store_true",
                        help="allow completed lanes of restored sessions with a later failed lane")
    args = parser.parse_args()
    selected = [v for v in json.loads(args.receipts.read_text())
                if not args.run or args.run == v["run"]]
    if not selected:
        parser.error("no matching lanes")
    for lane in selected:
        for row in measurements(lane, args.include_partial):
            print(json.dumps(row))
