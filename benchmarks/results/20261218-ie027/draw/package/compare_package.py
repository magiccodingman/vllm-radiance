"""Compare all replay targets to preserved direct solo receipts and check overlap."""
from pathlib import Path
import json
import sys

old, new = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
out = {"session": new["session"], "panel_pass": new["passed"], "lanes": {}}
for lane, arm in new["arms"].items():
    stats = [json.loads(line) for line in Path(lane, "counters.jsonl").read_text().splitlines()]
    rows = out["lanes"][lane] = dict(peak=max(s["num_requests_running"] for s in stats),
        preemptions=max(s["num_preemptions_total"] for s in stats), mismatch={}, overlap=0)
    for case, variants in arm["cases"].items():
        control = old["arms"]["direct"]["cases"][case]["solo"]["target"]
        for mode, rec in variants.items():
            t = rec["target"]
            assert t["messages_sha256"] == control["messages_sha256"]
            diff = [k for k in ("text_sha256","completion_tokens","finish_reason","prompt_tokens") if t[k]!=control[k]]
            if diff:
                rows["mismatch"][case+"-"+mode] = diff
            if "peer" in rec:
                p = rec["peer"]
                rows["overlap"] += int(max(x["offset_ns"]+x["ttft_ms"]*1e6 for x in (t,p)) <
                                       min(x["offset_ns"]+x["elapsed_ns"] for x in (t,p)))
out["pass"] = new["passed"] and all(not r["mismatch"] and r["peak"]==2 and r["preemptions"]==0
                                     and r["overlap"]==8 for r in out["lanes"].values())
print(json.dumps(out,indent=2))
sys.exit(int(not out["pass"]))
