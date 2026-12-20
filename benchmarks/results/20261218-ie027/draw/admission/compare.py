"""Compare isolated admission against prior solo and staggered controls."""
import json
import hashlib
from pathlib import Path
import sys
from run_betterbench_receipted import summarize


def records(folder, count):
    assert summarize(folder)["requests"] == {"ok": count}
    return [json.loads(p.read_text())["record"] for p in sorted(folder.glob("request-*.json"))]


def same(a,b):
    assert a["messages_sha256"] == b["messages_sha256"] and a["prompt_tokens"] == b["prompt_tokens"]
    return all(a[k] == b[k] for k in ("text_sha256", "completion_tokens", "finish_reason"))


lane = Path(sys.argv[1])
rows = records(lane/"receipts", 10)
prior = records(Path(sys.argv[2])/"direct/receipts", 16)
counters = [json.loads(line) for line in (lane/"counters.jsonl").read_text().splitlines()]
result = dict(session=Path.cwd().name, lane=lane.name, cases={},
              manifest=hashlib.sha256((lane/"inputs.sha256").read_bytes()).hexdigest(),
              peak_running=max(c["num_requests_running"] for c in counters),
              preemptions=max(c["num_preemptions_total"] for c in counters))
for i in (156,204):
    solo,late,p1,repeat,p2 = rows[:5]
    del rows[:5]
    orig,_,old,peer = prior[:4]
    del prior[:8]
    cell = result["cases"][i] = dict(solo_ok=same(solo,orig),
        target_ok=[same(t,orig) for t in (late,repeat)],
        old_late_match=[same(t,old) for t in (late,repeat)],
        peer_ok=[same(p,peer) for p in (p1,p2)],
        lengths=[t["completion_tokens"] for t in (solo,late,repeat)],
        peer_ttft_ms=[p["ttft_ms"] for p in (p1,p2)])
    for t,p in [(late,p1),(repeat,p2)]:
        assert t["offset_ns"] < p["offset_ns"] < p["offset_ns"] + p["ttft_ms"]*1e6 < t["offset_ns"]+t["elapsed_ns"]
print(json.dumps(result,indent=2))
