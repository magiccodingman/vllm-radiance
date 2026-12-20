"""Reduce isolated lease data. No prompt strings or server logs required in git."""
import hashlib
import json
from pathlib import Path
import sys

from profile import IMAGE, PINS


def load(run):
    times = {event:float(t) for t,event in (x.split() for x in
             (run/"session-timing.tsv").read_text().splitlines())}
    samples = list(map(json.loads,open(run/"resources.jsonl")))
    plan=json.load(open(run/"plan.json"))
    receipt=dict(id=run.name, status=int((run/"exit-status.txt").read_text()),
                 restored=json.load(open(run/"restored-stream.json"))["done"],
                 image=IMAGE, arms=[])
    assert receipt["restored"] and "restore_end" in times
    for i,(bits,tp,tasks,opts) in enumerate(plan):
        lane=f"a{i}"
        if lane+"-start" not in times:
            continue
        folder=run/lane
        rows=folder/"rows"
        arm=dict(bits=bits,revision=PINS[bits][0],tp=tp,options=opts,tasks=tasks,
                 config=(folder/"config.yaml").read_text(),completed=lane+"-end" in times)
        receipt["arms"].append(arm)
        if rows.exists():
            arm["records"]=list(map(json.loads,open(rows)))
            arm["sha256"]=hashlib.sha256(rows.read_bytes()).hexdigest()
        for path in sorted(run.glob(f"{run.name}-{lane}*.log")):
            arm.setdefault("server",[]).append([x.strip() for x in path.read_text(errors="replace").splitlines()
                if any(t in x for t in ("loaded on card(s)", "vram split ", "sessions at ", "speculation:",
                   "chunk geometry:", "device: AQL", "device: the 2 cards", "startup stopped:", "DID NOT FIT",
                   "out of memory", "E model ", "GPU Hang", "E no model", "tp wire:", "radiance: museglimmer:", "E startup stopped", "radiance: --kv-cache-dtype", "E[0] declare:", "E[0] placement:", "E[0] model"))][:18])
        if lane+"-ready" not in times:
            continue
        start=times[lane+"-ready"]
        arm["load_s"]=round(start-times[lane+"-start"],2)
        s=[x for x in samples if start<=x["t"]<=times.get(lane+"-end",times["restore_begin"])]
        if s:
            arm.update(sample_count=len(s),
                peak_gib=[round(max(x["cards"][j]["mem_info_vram_used"] for x in s)/2**30,3) for j in (0,1)],
                busy_pct=[round(sum(x["cards"][j]["gpu_busy_percent"] for x in s)/len(s),1) for j in (0,1)],
                min_available_gib=round(min(x["kib"]["MemAvailable"] for x in s)/2**20,2),
                swap_pages=[a-b for a,b in zip(s[-1]["swap_pages"],s[0]["swap_pages"])])
    return receipt


if __name__=="__main__":
    print(json.dumps(load(Path(sys.argv[1])),indent=2))
