"""Independently compare a live layer-2 QKVZ substitution against the sealed six-wave panel."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from assess_dense_run_disposition import peer_history, resource_check, restore_check, workload_check
from replay_dense_qkvz_frames import frames, WEIGHTS
from assess_grouped_wire import assess_grouped

CANONICAL = (
    "665e7f2ee621fbd4babedc31d1da9fcfb1232126ce9a2d5731b1714f8eb6f858",
    "2501af9fb1517ada04bf857e58c7dd68ac1d937586eb65a52edd0e71152e7814",
)
ROWS = (2164,2164,2164,2168,2292,2292)
GDN = ("input","qkvz","ba","post-conv","core","gate-z","normalized")


def require(truth, message):
    if not truth:
        raise ValueError(message)


def rowsplit(path, offset, size):
    with path.open("rb") as raw:
        before=sha256(raw.read(offset)).hexdigest()
        digest=sha256()
        for chunk in iter(lambda:raw.read(1024*1024), b""):
            digest.update(chunk)
    require(path.stat().st_size==size, "output size differs")
    return before,digest.hexdigest()


def line_records(root, name):
    with (root/"observations"/name).open() as source:
        return [json.loads(line) for line in source]


def boundary(root, frozen, rank, mode):
    result={}
    for stem,n in (("mixed-boundary",280),("layer2-mixed-gdn",7)):
        name=f"{stem}-rank-{rank}.jsonl"
        gold=line_records(frozen,name)
        cur=line_records(root,name)
        order=[(wave,stage) for wave in range(6) for stage in range(n)
               if not (stem=="layer2-mixed-gdn" and wave==3 and GDN[stage]=="post-conv")]
        require(len(gold)==len(cur)==len(order), f"incomplete boundary series {name}")
        first={}
        stage_counts={}
        for i,(a,b) in enumerate(zip(gold,cur,strict=True)):
            wave,stage=order[i]
            require((a["stage"],a["rows"],a.get("layer"),a["row_shape"],a["dtype"],a["rank"])==
                    (b["stage"],ROWS[wave],b.get("layer"),b["row_shape"],b["dtype"],rank) and b["rows"]==ROWS[wave],
                    f"mismatched boundary order {name}/{i}")
            compare_all=mode=="noop" or wave==3
            if stem=="mixed-boundary":
                compare_all |= a["layer"]<2 or (a["layer"]==2 and a["stage"] in ("entry","attention-input"))
            else:
                require(a['stage']==GDN[stage],"GDN event order differs")
                compare_all |= a["stage"] in ("input","ba")
            if compare_all:
                require(a==b,f"control boundary changed {name}/{i}")
            if stem=="layer2-mixed-gdn" or a["layer"]==2:
                if wave in (4,5) and "history" in b:
                    ref=cur[stage]
                    delta=sum(u!=v for u,v in zip(ref["history"],b["history"],strict=True))
                    require(len(b["history"])==34, "invalid focal block count")
                    stage_counts.setdefault(str(wave),{})[a["stage"]]=delta
            if wave in (4,5) and stem=="mixed-boundary":
                ref=cur[stage]
                key="history" if "history" in ref else "row_sha256"
                require(key in b and ("history" in ref)==("history" in b),"observer coverage changed")
                if ref[key]!=b[key] and str(wave) not in first:
                    first[str(wave)]={"layer":a["layer"],"stage":a["stage"],"coverage":key}
        result[stem]=dict(focal_solo_vs_mixed_differing_blocks=stage_counts,first_unequal=first)
    return result


def receipt_inventory(root):
    for kind in ("substitution","consumer"):
        names={p.name for p in (root/"observations").glob(f"dense-qkvz-{kind}-rank*-wave*.json")}
        require(names=={f"dense-qkvz-{kind}-rank{rank}-wave{i}.json" for rank in (0,1) for i in range(6)},
                "missing or unexpected per-wave receipts")


def check(root, frozen, mode):
    require(root.resolve()!=frozen.resolve(),"self reference")
    for guard in (peer_history,resource_check,restore_check,workload_check):
        guard(root)
    receipt_inventory(root)
    archived=frames(frozen)
    current=frames(root)
    result={"scope":"Six-wave causal serving observation", "mode":mode,"ranks":{},"wire":{}}
    for rank in (0,1):
        _,gold=archived[rank]
        _,new=current[rank]
        for i,((_,gp,rows,gd),(source,np,_,nd)) in enumerate(zip(gold,new,strict=True)):
            expected=ROWS[i]
            require(rows==expected,"wave shape changed")
            name=f"layer2-attention-dense-live-rank{rank}-{i}.json"
            require(json.loads((root/"observations"/name).read_bytes())==
                    json.loads((frozen/"observations"/name).read_bytes()),"preceding HC path differs")
            offset=(rows-2164)*6144*2
            prefix,focal=rowsplit(np,offset,rows*6144*2)
            require(gd==nd,"retained native packed output changed before intervention")
            arm=json.loads((root/"observations"/f"dense-qkvz-substitution-rank{rank}-wave{i}.json").read_bytes())
            consumer=json.loads((root/"observations"/f"dense-qkvz-consumer-rank{rank}-wave{i}.json").read_bytes())
            expected_mode="bypass" if i==3 else ("noop" if mode=="noop" else "apply")
            require((arm["rank"],arm["wave"],arm["rows"],arm["start"],arm["mode"])==
                    (rank,i,rows,rows-2164,expected_mode),"wrong intervention identity")
            require((consumer["rank"],consumer["wave"],consumer["rows"],consumer["start"])==
                    (rank,i,rows,rows-2164),"wrong consumer identity")
            with source.open("rb") as stream:
                from hashlib import file_digest
                require(arm["input_sha256"]==file_digest(stream,"sha256").hexdigest()
                        and arm["weight_sha256"]==WEIGHTS[rank],"source input or weight differs")
            require(arm["stock_sha256"]==gd and consumer["peer"]==prefix==arm["peer_sha256"]
                    and arm["post_sha256"]==consumer["full"],"post-hook packed or peer evidence differs")
            if i==3:
                require(arm["canonical_focal_sha256"] is None and arm["workspace_bytes"]==0,"bypass computed candidate")
            else:
                require(0<arm["workspace_bytes"]<=256*1024**2,"candidate workspace outside accepted boundary")
                require(arm["canonical_focal_sha256"]==CANONICAL[rank],"candidate computation differs")
            if mode=="noop" or i==3:
                require(consumer["full"]==gd,"no-op or held-out consumer bytes differ")
            else:
                require(consumer["focal"]==CANONICAL[rank],"consumer differs from independent full-word oracle")
        result["ranks"][rank]=boundary(root,frozen,rank,mode)
    for i in range(6):
        path=Path("solo" if i<3 else "grouped")/f"{i%3}.json"
        current=json.loads((root/path).read_bytes())
        gold=json.loads((frozen/path).read_bytes())
        require(set(current)==set(gold),"wire fields changed")
        if mode=="noop" or i==3:
            require(current==gold,"held-out or no-op complete wire differs")
        if "peer" in gold:
            require(current["peer"]==gold["peer"],"peer wire differs")
        a,b=gold["focal"],current["focal"]
        require(a["prompt_token_ids"]==b["prompt_token_ids"],"focal prompt changed")
        x,y=a["logprobs"]["token_logprobs"],b["logprobs"]["token_logprobs"]
        require(len(a["token_ids"])==len(b["token_ids"])==len(x)==len(y)==32,"incomplete output")
        result["wire"][i]=dict(focal_tokens_equal=a["token_ids"]==b["token_ids"],finish_equal=a["finish_reason"]==b["finish_reason"],
                text_equal=a["text"]==b["text"],peer_full_wire_equal=True if "peer" in gold else None,
                logprobs_exact=a["logprobs"]==b["logprobs"], selected_differing=sum(m!=n for m,n in zip(x,y,strict=True)),
                max_abs_selected=max(abs(m-n) for m,n in zip(x,y,strict=True)))
    result["within_arm_wire"]=assess_grouped(root/"solo",root/"grouped")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture",type=Path);p.add_argument("frozen",type=Path)
    p.add_argument("--mode",choices=("noop","candidate"),required=True)
    args=p.parse_args()
    print(json.dumps(check(args.capture,args.frozen,args.mode),indent=2))
