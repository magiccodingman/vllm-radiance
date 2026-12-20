"""Authenticate the stock captures, authentic consumer, bypass and downstream history separately."""
from hashlib import sha256
import json
from pathlib import Path
import argparse

from assess_dense_qkvz_causal import check, require, line_records, rowsplit
from assess_dense_layer2_mlp_trace import summarize, HC, MOE, ROWS
from replay_dense_qkvz_frames import raw_frame


CONTROL = 'd9552493f6a4d21f269f0fa71e82c524c2ba690c8a0f79f57b07caf700289899'

def grade(run, control, frozen, mode, certificate):
    raw=certificate.read_bytes()
    require(sha256(raw).hexdigest()=="f2c3d4de98cd0be78c4220166b4dfd2d7ef8eaf4b9d9d5b16c19002ac58d6464","wrong CPU reference")
    cert=json.loads(raw)
    upstream=check(run,frozen,"candidate")
    obs=run/"observations"
    expected={f"layer2-mlp-hcup-consumer-rank{rank}-wave{wave}.json" for rank in (0,1) for wave in range(6)}
    require({p.name for p in obs.glob("layer2-mlp-hcup-consumer-rank*-wave*.json")}==expected,"consumer inventory changed")
    wire_comparison={}
    for wave in range(6):
        wire=Path("solo" if wave<3 else "grouped")/f"{wave%3}.json"
        actual,reference=[json.loads((base/wire).read_bytes()) for base in (run,control)]
        if mode=="noop" or wave==3:
            require(actual==reference,"no-op or held-out wire changed")
        require(actual.get("peer")==reference.get("peer"),"peer wire changed from preceding arm")
        a,b=actual["focal"],reference["focal"]
        la,lb=a["logprobs"]["token_logprobs"],b["logprobs"]["token_logprobs"]
        wire_comparison[wave]=dict(tokens_exact=a["token_ids"]==b["token_ids"],text_exact=a["text"]==b["text"],
                finish_exact=a["finish_reason"]==b["finish_reason"],full_logprobs_exact=a["logprobs"]==b["logprobs"],
                selected_different=sum(x!=y for x,y in zip(la,lb,strict=True)),
                max_abs_selected=max(abs(x-y) for x,y in zip(la,lb,strict=True)))
    results={}
    manifest=sorted((control/"observations").glob("*.jsonl"))
    seal=sha256("".join(p.name+" "+sha256(p.read_bytes()).hexdigest()+"\n" for p in manifest).encode()).hexdigest()
    require(seal==CONTROL,"incomplete or changed observer-off streams")
    heldout={}
    for ref in manifest:
        prior=line_records(control,ref.name)
        now=line_records(run,ref.name)
        require([x["rows"] for x in prior]==[x["rows"] for x in now],"wave packing changed in "+ref.name)
        mask=[i for i,x in enumerate(prior) if x["rows"]==2168]
        require(all(prior[i]==now[i] for i in mask),"held-out record changed in "+ref.name)
        heldout[ref.name]=len(mask)
        for key in ("layer2-gdn","layer2-mixed-gdn","attention-family-layer2","mixed-gdn","layer0","layer1","ple-kv","hc-up","attention-mix","moe-projection"):
            if ref.name.startswith(key) or mode=="noop":
                require(line_records(control,ref.name)==line_records(run,ref.name),f"upstream observer changed: {ref.name}")
                break
    for rank in (0,1):
        data=[]
        for wave,rows in enumerate(ROWS):
            name=f"layer2-mlp-hcup-rank{rank}-wave{wave}.json"
            curr=json.loads((obs/name).read_bytes());prior=json.loads((control/"observations"/name).read_bytes())
            require(curr==prior,"raw native custody or weight descriptor differs")
            input_hash,output_hash=cert["packed_inputs_and_outputs"][rank][wave]
            for stage,width,h in (("silu",256,input_hash),("up",8192,output_hash)):
                rec=curr[stage];path=raw_frame(obs,rec,f"layer2-mlp-hcup-rank{rank}-case{wave}-{stage}.raw",rows,width)
                require(rec["sha256"]==h,"native packed matrix differs from independent manifest")
            prefix,stock_focal=rowsplit(path,(rows-2164)*8192*2,rows*8192*2)
            c=json.loads((obs/f"layer2-mlp-hcup-consumer-rank{rank}-wave{wave}.json").read_bytes())
            require((c["rank"],c["wave"],c["rows"],c["start"],c["mode"],c["bypass"])==
                    (rank,wave,rows,rows-2164,mode,wave==3),"consumer geometry/identity differs")
            require(c["stock"]==output_hash and c["peer"]==prefix,"stock reference or nonfocal bytes changed")
            if mode=="noop" or wave==3:
                require(c["focal"]==stock_focal and c["full"]==output_hash,"no-op or held-out consumer changed")
            else:
                require(c["focal"]==cert["canonical"],"actual consumed focal differs from independent reference")
            data.append(c)
        stages={}
        for name,seq in ((f"mlp-family-layer2-rank-{rank}.jsonl",HC),(f"layer2-moe-rank-{rank}.jsonl",MOE)):
            rows=line_records(run,name);stock=line_records(control,name)
            stages[name]=summarize(rows,seq,rank)
            for i,(a,b) in enumerate(zip(rows,stock,strict=True)):
                wave,k=divmod(i,len(seq))
                if wave==3 or mode=="noop" or (seq==HC and k<=HC.index("combine-up")):
                    require(a==b,f"unexpected upstream/held-out change in {name} wave {wave}")
        results[rank]={"consumer":data,"new_boundary_differences":stages}
    return dict(run=run.name,observer_off=control.name,mode=mode,ranks=results,wire_vs_previous=wire_comparison,heldout_records_per_stream=heldout,upstream=upstream)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("run","control","frozen","certificate"):p.add_argument(name,type=Path)
    p.add_argument("--mode",choices=("noop","apply"),required=True)
    a=p.parse_args();print(json.dumps(grade(a.run,a.control,a.frozen,a.mode,a.certificate),indent=2))
