"""Require the older sealed live witness and independently certified substitutions."""
import json
from pathlib import Path
import sys

from assess_shared_projection_rows import assess


def summarize(previous, current):
    frozen=assess(previous,current)
    measurements={}
    expected={("main_qkv",2718),("main_qkv",2725),("gdn_qkvz",2718),("gdn_qkvz",2725)}
    sites={"main_qkv":"main-qkv-causal","gdn_qkvz":"gdn4-causal"}
    for rank in (0,1):
        rows=[json.loads(line) for line in (current/f"mhm-rows-rank{rank}.jsonl").read_text().splitlines()]
        if len(rows)!=4 or {(x["site"],x["packed"]) for x in rows}!=expected:
            raise ValueError(f"missing or duplicate certified projection at rank {rank}")
        hashes={}
        for site,prefix in sites.items():
            for line in (previous/f"{prefix}-rank{rank}.jsonl").read_text().splitlines():
                row=json.loads(line)
                hashes[site,row["packed"]]=(row["output_sha256"],row["rows"])
        for row in rows:
            if (row["rank"]!=rank or row["fallback_requested"]*8>row["rows"]*(4608 if row["site"]=="main_qkv" else 6144)
                    or row["explicit_bytes"]<=0 or (row["canonical_sha256"],row["rows"])!=hashes[row["site"],row["packed"]]):
                raise ValueError("certificate receipt does not bind the exact sealed intervention")
        measurements[rank]=rows
    return {"frozen":frozen,"diagnostic_invocations":measurements}


if __name__=="__main__":
    print(json.dumps(summarize(*map(Path,sys.argv[1:])),indent=2))
