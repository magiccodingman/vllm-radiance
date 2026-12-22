"""Summarize a TP1 screen, including peak concurrency and whole-output comparisons."""
import json
import statistics
import sys
from pathlib import Path

from flagship import measurements


def summarize(lane, control):
    if lane["visible"] != "0" or lane["replicas"] != 1 or lane["plan"][1] != 1:
        raise ValueError("expected one visible GPU and one TP1 process")
    if not any("loaded on card(s) 0 in " in line for line in lane["placement"]):
        raise ValueError("missing placement receipt")
    rows = list(measurements(lane))
    result = dict(run=lane["run"], lane=lane["lane"], rows=rows)
    if "natural" in lane:
        natural = lane["natural"]
        result["checks"] = sum(x["matched"] for w in natural for x in w["rows"])
        result["natural_tps"] = [
            sum(x["tokens"] for w in group for x in w["rows"]) / sum(w["elapsed"] for w in group)
            for group in (natural[:4], natural[4:])]
    if "mix" in lane:
        def hashes(arm):
            return [(w["case"], w["sampled"], digest) for w in arm["mix"] for digest in w["hashes"]]
        result["fixed_hash_matches"] = sum(a == b for a, b in zip(hashes(lane), hashes(control), strict=True))
    cache = iter(lane["cache"])
    result["long"] = []
    for wave in lane["rows"]:
        if wave["context"] <= 2048:
            continue
        hits = []
        for _ in wave["rows"]:
            length, hit = next(cache)
            if length != wave["context"] or not 0 <= hit <= length:
                raise ValueError("cache receipt out of order")
            hits.append(hit)
        # Client requests were launched together. Overlap is approximate:
        # each first-token and completion time is relative to its own start.
        spans = [(x["ttft"], x["duration"]) for x in wave["rows"]]
        overlap = max(sum(begin <= t < end for begin, end in spans) for t, _ in spans)
        result["long"].append(dict(input=length, output=wave["count"], peak=wave["peak"],
                                   approx_output_overlap=overlap,
                                   completed=len(hits), cached_range=[min(hits), max(hits)],
                                   ttft50=statistics.median(x["ttft"] for x in wave["rows"]),
                                   ttft95=wave["ttft95"], aggregate=wave["tps"]))
    if next(cache, None) is not None:
        raise ValueError("unexpected cache receipts")
    return result


if __name__ == "__main__":
    lanes = json.loads(Path(sys.argv[1]).read_text())
    base = next(x for x in lanes if x["run"] == "muse-solo-VaFrdsK3" and x["lane"] == "a0")
    for arm in lanes:
        print(json.dumps(summarize(arm, base)))
