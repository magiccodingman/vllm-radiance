"""Verify both layer-two MoE projections against the independent dense CPU reference."""
from hashlib import sha256
import argparse
import json
from pathlib import Path
import resource
import numpy as np

from audit_hc_up_sparse_consensus import checkpoint_bf16_words
from certify_dense_qkvz_frames import partition
from dense_layer2_moe_capture import ROWS, WEIGHTS
from replay_dense_qkvz_frames import raw_frame
from replay_layer0_moe_projections import TENSOR_KEYS
from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16
from qwen_r9700_lab.dense_bf16_certificate import certified_tiles

MOE=("d0b8938908f8588468b183852c7234c682f1db017aa3e54fe18ee6465f415ff9",
     "ce5be4d2762db90411699103c581820b7a61f82a29276ec3f608cb3243ff892e")
HC=("a0473026db24f04451b4b7c3000888925dec207df8af46491292803a30dc9110",
    "ab0e148edbcf5deedbfdfc4647e29e830b2b616fd2e0e44310660fafc2b85bff")


def records(root,name,expected,stage):
    data=(root/name).read_bytes()
    if sha256(data).hexdigest()!=expected:
        raise ValueError(f"unmatched reference history {name}")
    return [r for r in map(json.loads,data.splitlines()) if r["stage"]==stage]


def verify_history(matrix, record, start):
    expected=[dict(start=i,stop=min(i+64,2164),sha256=sha256(matrix[start+i:start+min(i+64,2164)]).hexdigest())
              for i in range(0,2164,64)]
    if expected!=record["history"]:
        raise ValueError("raw operand does not reproduce frozen history")


def site_frames(root,rank,site):
    k,n=(2048,256) if site=="router" else (256,2048)
    outputs=records(root,f"layer2-moe-rank-{rank}.jsonl",MOE[rank],site)
    inputs=records(root,f"mlp-family-layer2-rank-{rank}.jsonl",HC[rank],"combine-output")
    cases=[]
    for wave,(rows,y,x) in enumerate(zip(ROWS,outputs,inputs,strict=True)):
        rec=json.loads((root/f"dense-layer2-{site}-rank{rank}-wave{wave}.json").read_bytes())
        if (rec["rank"],rec["stage"],rec["rows"],rec["wave"],rec["start"],rec["weight"])!=(
                rank,site,rows,wave,rows-2164,WEIGHTS[site][rank]):
            raise ValueError("invalid native projection frame")
        tensors=[]
        for name,width in (("input",k),("output",n)):
            raw=raw_frame(root,rec[name],f"dense-layer2-{site}-rank{rank}-case{wave}-{name}.raw", rows,width)
            tensor=np.memmap(raw,dtype="<u2",mode="r",shape=(rows,width))
            if name=="output" or site=="router":
                verify_history(tensor,y if name=="output" else x,rows-2164)
            tensors.append(tensor)
        cases.append(tensors)
    return cases


def dense(lhs,weight):
    out=np.empty((len(lhs),len(weight)),dtype="<u2")
    fallbacks=samples=0
    rng=np.random.default_rng(20261211)
    for offset,tile,count in certified_tiles(lhs,weight,tile_rows=32):
        out[offset:offset+len(tile)]=tile
        r,c=int(rng.integers(len(tile))),int(rng.integers(len(weight)))
        if tile[r,c]!=exact_dot_bf16(lhs[offset+r].tolist(),weight[c].tolist()):
            raise ValueError("independent integer sample differs")
        samples+=1
        fallbacks+=count
    return out,dict(integer_fallbacks=fallbacks,integer_samples=samples,sha256=sha256(out).hexdigest())


def qualify(root,model):
    if not 0 < resource.getrlimit(resource.RLIMIT_AS)[0]<=1024**3 or len(list(Path("/proc/self/task").iterdir()))!=1:
        raise ValueError("require 1 GiB maximum address space and one thread")
    report={}
    for site in WEIGHTS:
        arms={}
        for rank in range(2):
            cases=site_frames(root/"observations",rank,site)
            k,n=(2048,256) if site=="router" else (256,2048)
            key="model.language_model.layers.2.mlp."+TENSOR_KEYS[site]
            weight=checkpoint_bf16_words(model,key,(n,k if site=="router" else k*2))
            if site!="router":
                weight=np.ascontiguousarray(weight[:,k*rank:k*(rank+1)])
            if sha256(weight).hexdigest()!=WEIGHTS[site][rank]:
                raise ValueError("loaded weight differs from checkpoint shard")
            packed=[[sha256(t).hexdigest() for t in case] for case in cases]
            if site=="router" and rank==1 and packed!=arms[0]["packed"]:
                raise ValueError("replicated router full frames differ between ranks")
            for i,j in ((0,1),(0,2),(4,5)):
                if packed[i]!=packed[j]:
                    raise ValueError("within-geometry operands or outputs differ")
            x0,y0=cases[0]
            x1,y1=[x[-2164:] for x in cases[4]]
            equal=np.array_equal(x0,x1)
            ref0,stat0=dense(x0,weight)
            ref1,stat1=(ref0,stat0) if equal else dense(x1,weight)
            arm=dict(site=site,rank=rank,weight=WEIGHTS[site][rank],key=key,packed=packed,
                     words=len(y0)*n,matched_focal_operand=equal,
                     focal_inputs=[sha256(x0).hexdigest(),sha256(x1).hexdigest()],
                     solo=stat0,mixed=stat1,solo_wrong=int(np.count_nonzero(y0!=ref0)),
                     mixed_wrong=int(np.count_nonzero(y1!=ref1)),
                     stock_solo_mixed=int(np.count_nonzero(y0!=y1)))
            if equal:
                arm.update(partition(ref0,y0,y1))
            else:
                arm["reference_solo_mixed"]=int(np.count_nonzero(ref0!=ref1))
            arms[rank]=arm
        report[site]=arms
    return dict(capture=root.name,reference="tnz73zi5",sites=report,
                scope="Layer-two native linear outputs only. Consumed top-k routes and downstream model behavior require separate evidence.",
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture",type=Path);p.add_argument("model",type=Path)
    a=p.parse_args();print(json.dumps(qualify(a.capture,a.model),indent=2))
