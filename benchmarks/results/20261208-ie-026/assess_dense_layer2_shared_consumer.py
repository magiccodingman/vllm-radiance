"""Compare pre- and post-weighting receipts; the separate physical run gate owns wire fidelity."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from dense_layer2_shared_reference import CERT_SHA, ROWS, SITE


def assess(noop,apply,certificate):
    if noop.resolve()==apply.resolve() or sha256(certificate.read_bytes()).hexdigest()!=CERT_SHA:
        raise ValueError("identical arms or wrong certificate")
    plan=json.loads(certificate.read_bytes())["sites"][SITE]
    names={f"shared-down-consumer-rank{r}-wave{w}.json" for r in range(2) for w in range(6)}
    gates={}
    for arm,mode in ((noop,"noop"),(apply,"apply")):
        obs=arm/"observations"
        if {p.name for p in obs.glob("shared-down-consumer-*.json")}!=names:
            raise ValueError("incomplete consumer receipts")
        cells={}
        for rank in (0,1):
            for wave,rows in enumerate(ROWS):
                v=json.loads((obs/f"shared-down-consumer-rank{rank}-wave{wave}.json").read_bytes())
                ref=plan[str(rank)]
                correction=mode=="apply" and wave!=3
                if ((v["rank"],v["case"],v["rows"],v["start"],v["mode"])!=(rank,wave,rows,rows-2164,mode)
                        or v["apply"] is not correction or v["stock"]!=ref["packed"][wave][1]
                        or (correction and v["expected_focal"]!=ref["solo"]["sha256"])
                        or (not correction and v["consumed"]!=v["stock"])
                        or any(re.fullmatch("[0-9a-f]{64}",v[k]) is None for k in (
                            "consumed","expected_peer","expected_focal","gated_full","gated_focal","gated_peer"))):
                    raise ValueError("invalid correction or post-consumer payload")
                cells[rank,wave]=v
        gates[mode]=cells
    summary={}
    for rank in (0,1):
        for wave in range(6):
            a,b=(gates[m][rank,wave] for m in ("noop","apply"))
            if (a["expected_peer"]!=b["expected_peer"] or a["gated_peer"]!=b["gated_peer"]
                    or (wave==3 and (a["consumed"]!=b["consumed"] or a["gated_full"]!=b["gated_full"]))):
                raise ValueError("shared-down peers or held-out post-gate result changed")
        summary[rank]={
            mode:{"post_gate_focal_equal_across_shapes":cells[rank,0]["gated_focal"]==cells[rank,4]["gated_focal"]}
            for mode,cells in gates.items()}
        for mode,cells in gates.items():
            for i,j in ((0,1),(0,2),(4,5)):
                for key in ("consumed","gated_full","gated_focal","gated_peer"):
                    if cells[rank,i][key]!=cells[rank,j][key]:
                        raise ValueError("within-geometry consumer repeat drift")
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("noop","apply","certificate"):
        p.add_argument(name,type=Path)
    a=p.parse_args(); print(json.dumps(assess(a.noop,a.apply,a.certificate),indent=2))
