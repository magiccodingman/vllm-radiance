"""Bind held-out API timings to both rank-local certified projection events."""
import json
from pathlib import Path
import statistics
import sys

SITES={"main_qkv","gdn_qkvz"}


def assess(root):
    cases=json.loads((root/"serving.json").read_text())
    if len(cases)!=3:
        raise ValueError("held-out serving matrix is incomplete")
    result={}
    for rank in (0,1):
        events={}
        for line in (root/"capture"/f"rank{rank}.jsonl").read_text().splitlines():
            entry=json.loads(line)
            parts=entry["request"].split("-")
            mode,serial=parts[3],int(parts[4])
            if entry["rank"]!=rank or entry["mode"]!=mode or entry["site"] not in SITES:
                raise ValueError("unexpected rank or live descriptor")
            key=mode,serial,entry["site"]
            if key in events:
                raise ValueError("double invocation for one controlled request")
            events[key]=entry
        for case in cases:
            calls=[x for mode in case["repeats"].values() for x in mode]
            if case["check"] is not None: calls.append(case["check"])
            for call in calls:
                for site in SITES:
                    row=events[call["mode"],call["serial"],site]
                    if row["rows"]!=case["prompt_tokens"]:
                        raise ValueError("cached or chunked request entered a fresh-prefill test")
                    if call["mode"]=="check" and not row["exact_crosscheck"]:
                        raise ValueError("marked check did not use an independent exact oracle")
                    if call["mode"]=="cert" and row["certified_ms"]<=0:
                        raise ValueError("missing certified device timing")
            case.setdefault("rank_operation",{})[rank]={
                site:dict(certified_ms=statistics.median(
                    events["cert",x["serial"],site]["certified_ms"] for x in case["repeats"]["cert"]),
                    peak_temporary_bytes=max(events["cert",x["serial"],site]["temporary_bytes"] for x in case["repeats"]["cert"]),
                    max_fallback_requested=max(events["cert",x["serial"],site]["fallback_requested"] for x in case["repeats"]["cert"]))
                for site in SITES
            }
        result[rank]=len(events)
    return {"cases":cases,"guarded_event_counts":result}


if __name__=="__main__":
    print(json.dumps(assess(Path(sys.argv[1])),indent=2))
