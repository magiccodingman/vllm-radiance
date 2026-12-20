"""Compare adjacent one-second samples at constant occupancy without new admissions."""
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys


def report(root):
    samples = [json.loads(row) for row in (root / "counters.jsonl").read_text().splitlines()]
    grouped = defaultdict(list)
    for a, b in zip(samples, samples[1:]):
        n = int(a["num_requests_running"])
        if n not in (1, 2) or b["num_requests_running"] != n:
            continue
        if a["request_queue_time_seconds_count"] != b["request_queue_time_seconds_count"]:
            continue
        dt = (b["t"]-a["t"])/1e9
        if not .8 <= dt <= 1.2:
            continue
        def delta(k):
            return b[k]-a[k]
        proposed = delta("spec_decode_num_draft_tokens_total")
        if proposed <= 0:
            continue
        grouped[n].append((proposed,delta("spec_decode_num_accepted_tokens_total"),
                           delta("generation_tokens_total")/dt, proposed/dt/n))
    return {n:dict(windows=len(values), acceptance=sum(v[1] for v in values)/sum(v[0] for v in values),
                   median_output_tps=median(v[2] for v in values),
                   median_proposals_per_active_second=median(v[3] for v in values))
            for n,values in grouped.items()}


print(json.dumps({folder:report(Path(folder)) for folder in sys.argv[1:]}, indent=2))
