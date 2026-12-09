"""Resolve the four selected ROCTx regions to actual device launches."""
from hashlib import sha256
import json
from pathlib import Path
import sys


def main(captures, history):
    sys.path.insert(0, str(history))
    from assess_roctx import correlate

    markers = {f"ie019_{lane}-candidate0-trace_rank{rank}_m{rows}"
               for lane, rows in (("solo", 1), ("mixed", 1418)) for rank in range(2)}
    result = {}
    for path in sorted((captures / "profiler").glob("*_results.json")):
        raw = path.read_bytes()
        for report in json.loads(raw)["rocprofiler-sdk-tool"]:
            known = {x["value"] for x in report.get("strings", {}).get("marker_api", [])}
            for marker in markers & known:
                if marker in result:
                    raise ValueError(f"duplicate observed marker: {marker}")
                result[marker] = dict(correlate(report, marker), trace_sha256=sha256(raw).hexdigest())
    missing = sorted(markers - result.keys())
    return {"observed": result, "missing": missing}


if __name__ == "__main__":
    print(json.dumps(main(*map(Path, sys.argv[1:])), indent=2))
