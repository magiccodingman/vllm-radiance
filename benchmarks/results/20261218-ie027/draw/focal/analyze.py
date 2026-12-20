"""Direct-only BetterBench focal comparison. Never export prompt text or token IDs."""
from pathlib import Path
import hashlib
import json
from run_betterbench_receipted import summarize

d = Path("direct")
assert summarize(d/"receipts")["requests"] == {"ok": 16}
rows = [json.loads(p.read_text())["record"] for p in sorted((d/"receipts").glob("request-*.json"))]
out = dict(session=Path.cwd().name, cases={}, manifest=hashlib.sha256((d/"inputs.sha256").read_bytes()).hexdigest())
for case in (156, 204):
    report = out["cases"][case] = {}
    solo = rows[0]
    for mode in ("solo-off", "solo", "late-off", "late", "late-repeat"):
        target = rows.pop(0)
        assert target["messages_sha256"] == solo["messages_sha256"]
        if mode.startswith("late"):
            peer = rows.pop(0)
            assert peer["messages_sha256"] != solo["messages_sha256"]
        cell = report[mode] = dict(length=target["completion_tokens"], finish=target["finish_reason"],
                                   channels=target["text_sha256"])
        if mode.endswith("off"):
            continue
        events = [json.loads(line) for line in Path(f"trace/{case}-{mode}.jsonl").read_text().splitlines()]
        first = next(e for e in events if e["widths"] == [target["prompt_tokens"]])
        seq = [e for e in events if e["req"] == first["req"]]
        cell["extra_scheduled"] = len(seq) - cell["length"]
        assert 0 <= cell["extra_scheduled"] <= 1
        seq = seq[:cell["length"]]
        assert len(seq) == cell["length"], (len(seq),cell["length"])
        assert all(e["pos"] == target["prompt_tokens"]-1+i for i,e in enumerate(seq))
        if mode == "solo":
            ref = seq
            assert all(len(e["widths"]) == 1 for e in seq)
            continue
        mixed = next(i for i,e in enumerate(seq) if len(e["widths"]) == 2)
        cell["join"] = dict(step=mixed, **{k:seq[mixed][k] for k in ("j","widths","pos")})
        cell["first"] = {k:next((i for i,(a,b) in enumerate(zip(ref,seq)) if a[k]!=b[k]),None)
                         for k in ("hidden","logits","winner")}
        flip = cell["first"]["winner"]
        if flip is not None:
            cell["flip_margins"] = [s[flip]["margin"] for s in (ref,seq)]
        cell["same_as_late_off"] = cell["channels"] == report["late-off"]["channels"]
    assert all(report["solo"][k] == v for k,v in report["solo-off"].items())
assert not rows
print(json.dumps(out,indent=2))
