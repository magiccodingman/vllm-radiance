"""Retain exact selected live GEMM trace data after confirming focal fidelity."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from assess_layer5 import assess

LABELS = ("solo-candidate0-trace", "mixed-candidate0-trace")


def main(run, frozen, focal):
    checked = assess(run, frozen, focal)
    captures = run / "target" / "captures"
    dispatch = {}
    for rank in range(2):
        records = {}
        for label in LABELS:
            stem = captures / f"ie019-live-{label}-rank{rank}"
            metadata = json.loads(stem.with_suffix(".json").read_text())
            trace = stem.with_suffix(".trace").read_bytes()
            events = json.loads(trace)["traceEvents"]
            kernels = [{"name": e["name"], "launch": e.get("args", {})}
                       for e in events if str(e.get("cat", "")).lower() == "kernel"]
            records[label] = dict(events=metadata["events"], kernels=kernels,
                                  trace_sha256=sha256(trace).hexdigest())
        dispatch[rank] = records
    return dict(dispatch=dispatch, stock_fidelity=checked["stock_fidelity"],
                repeats=checked["candidate_repeatability"],
                full_logits=checked["timestamp_candidate_solo_vs_mixed"])


if __name__ == "__main__":
    run, frozen, focal = map(Path, sys.argv[1:])
    print(json.dumps(main(run, frozen, json.loads(focal.read_text())), indent=2))
