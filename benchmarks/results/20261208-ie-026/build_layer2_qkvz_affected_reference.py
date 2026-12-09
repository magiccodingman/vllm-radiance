"""Certify changed layer-2 rows while retaining the two original stock results."""
import json
from pathlib import Path
import torch

from replay_layer2_qkvz_native import PACKED, checkpoint_weight, sha
from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection

torch.set_num_threads(4)
root=Path("/captures")
model=Path("/model")
out=Path("/out")
receipts=json.loads(Path("/assessment.json").read_text())["ranks"]
saved={}
summary={}
for rank in (0,1):
    receipt=receipts[str(rank)]
    offsets=sorted(set(receipt["differing_offsets"]["qkv"]) | set(receipt["differing_offsets"]["z"]))
    if not offsets or len(offsets)>64:
        raise ValueError("one bounded descriptor can replace at most 64 focal rows")
    weight=checkpoint_weight(model,rank)
    if sha(weight)!=receipt["weight_sha256"]:
        raise ValueError("checkpoint shard changed")
    arms={}
    for packed,first in PACKED.items():
        frame=torch.load(root/f"qkvz-private-rank{rank}-m{packed}.pt",map_location="cpu",weights_only=True)
        live=next(x for line in (root/f"qkvz-layer2-rank{rank}.jsonl").read_text().splitlines()
                  if (x:=json.loads(line))["packed"]==packed)
        hidden=frame["packed_input"][first:]
        if sha(hidden)!=live["logical_input_sha256"]:
            raise ValueError("focal input capture disagrees with live receipt")
        stock=frame["focal_stock"]
        for part,a,b in (("qkv",0,4096),("z",4096,6144)):
            if [sha(row) for row in stock[:,a:b]] != live["parts"][part]:
                raise ValueError("saved stock output disagrees with live receipt")
        arms[packed]=(hidden[offsets], stock[offsets])
    left,right=(arms[m] for m in PACKED)
    if not torch.equal(left[0].view(torch.uint16),right[0].view(torch.uint16)):
        raise ValueError("reference input differs across placements")
    canonical,account=certify_tiled_fp64_bf16_projection(left[0],weight)
    saved[rank]={"offsets":offsets,"input":left[0],"canonical":canonical,
                 "stock":{m:parts[1] for m,parts in arms.items()}}
    summary[rank]=dict(rows=len(offsets),words=canonical.numel(),canonical_sha256=sha(canonical),
                       oracle_count=sum(tile["fp64_interval_certified"] for tile in account),
                       exact_rational_checks=sum(tile["exact_rational_checks"] for tile in account),
                       changed_words={m:int(torch.count_nonzero(parts[1].view(torch.uint16)!=canonical.view(torch.uint16)))
                                      for m,parts in arms.items()})
with (out/"oracle.pt").open("xb") as handle:
    torch.save(saved,handle)
print(json.dumps(summary,indent=2))
