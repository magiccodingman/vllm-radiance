"""Evaluate a sealed rank-local QKVZ substitution with stock and no-op controls."""
import json
from pathlib import Path
import sys

from assess import wire
from assess_gdn_family import assess
from assess_qsa3_causal import capture
from check_chain import compare_spans


def compare(root, prior):
    baseline=wire(prior)
    certificate=json.loads((root/"gdn4-certificate.json").read_text())
    output={}
    for mode in ("disabled","noop","canonical"):
        here=root/"receipts"/mode
        observed=wire(here)
        if mode!="canonical":
            assess(prior,here)
        for key in observed:
            fields=("prompt_sha256","cached","committed","finish")
            if any(observed[key][f]!=baseline[key][f] for f in fields):
                raise ValueError(f"{mode} changed request or response geometry")
        ranks={}
        for rank in (0,1):
            for stage in ("layer3-operands","main-qkv-causal","qsa3-causal","qkvz-causal","ple-causal","qkvz-layer4"):
                if capture(prior,stage,rank)!=capture(here,stage,rank):
                    raise ValueError(f"{mode} changed earlier or stock receiver {stage}")
            a,b=capture(here,"gdn4-causal",rank)
            c=certificate[str(rank)]
            if any(x["mode"]!=mode or x["rows"]!=c["rows"] for x in (a,b)):
                raise ValueError("live GDN causal control geometry does not match certificate")
            if mode=="canonical":
                if any(row["output_sha256"]!=c["canonical_sha256"] for row in (a,b)):
                    raise ValueError("sealed QKVZ result not observed")
            else:
                old=capture(root/"receipts"/"disabled","gdn4-causal",rank)
                if [x["output_sha256"] for x in (a,b)]!=[x["output_sha256"] for x in old]:
                    raise ValueError("stock no-op failed sealed output match")
            current=[x["spans"] for x in capture(here,"producer-spans",rank)]
            previous=[x["spans"] for x in capture(prior,"producer-spans",rank)]
            for left,right in zip(previous,current,strict=True):
                for name in left:
                    if (name.startswith("3:") or name=="4:attention-input") and left[name]!=right[name]:
                        raise ValueError(f"{mode} changed earlier producer span {name}")
            spans=compare_spans(*current)
            family=[x["stages"] for x in capture(here,"gdn-family",rank)]
            sampled={}
            for name,left in family[0].items():
                right=family[1][name]
                if left["offsets"]!=right["offsets"]:
                    raise ValueError("GDN diagnostic sampled different positions")
                sampled[name]=sum(x!=y for x,y in zip(left["rows"],right["rows"],strict=True))
            ranks[rank]={"full_span_different_counts":{name:len(rows) for name,rows in spans.items()},
                         "gdn_stage_different_counts":sampled}
        output[mode]={"ranks":ranks,"matches_stock_wire":{"/".join(key):v==baseline[key] for key,v in observed.items()}}
    return output


if __name__=="__main__":
    print(json.dumps(compare(*map(Path,sys.argv[1:])),indent=2))
