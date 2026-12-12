"""Grade observer-on versus the sealed dense trajectory and report newly sampled full histories."""
import argparse
import json
import re
from hashlib import sha256
from pathlib import Path

from assess_dense_qkvz_causal import check, line_records, require

HC=("entry","hc-residual","hc-injection","combine-combined","combine-normalized","combine-down",
    "combine-silu","combine-up","combine-output","mlp-output")
MOE=("router","shared-gate_up_proj","shared-down_proj","shared-gate","shared-output","experts-output","final-output")
ROWS=(2164,2164,2164,2168,2292,2292)


def summarize(records, stages, rank):
    require(len(records)==len(ROWS)*len(stages),"missing trace cells")
    result={}
    width=len(stages)
    for i,rec in enumerate(records):
        wave,idx=divmod(i,width)
        require((rec["rank"],rec["rows"],rec["stage"])==(rank,ROWS[wave],stages[idx]),"wrong observation order")
        hist=rec["history"]
        require([(b["start"],b["stop"]) for b in hist]==[(start,min(start+64,2164)) for start in range(0,2164,64)],
                "missing full focal block boundaries")
        require(all(set(b)=={"start","stop","sha256"} and isinstance(b["sha256"],str)
                    and re.fullmatch("[0-9a-f]{64}",b["sha256"]) for b in hist),"missing or malformed block digest")
        if wave in (1,2):
            require(hist==records[idx]["history"],"solo repeat drift")
        if wave in (4,5):
            if wave==5:
                require(hist==records[4*width+idx]["history"],"mixed repeat drift")
            base=records[idx]["history"]
            result.setdefault(str(wave),{})[rec["stage"]]=[j for j,(a,b) in enumerate(zip(base,hist,strict=True)) if a!=b]
    return result


def authenticated_streams(control, expected="58e8aaab800f5dac5acf94db2249f376e566233e186ddcec3730e2d0301e2b50"):
    paths=sorted((control/"observations").glob("*.jsonl"))
    require(all(p.is_file() and not p.is_symlink() for p in paths),"invalid frozen stream")
    manifest="".join(p.name+" "+sha256(p.read_bytes()).hexdigest()+"\n" for p in paths)
    require(sha256(manifest.encode()).hexdigest()==expected,"frozen stream inventory or content changed")
    return paths


def assess(run, control, frozen):
    result=check(run,frozen,"candidate")
    # Every prior complete tensor/observer stream is reproduced by the observer arm.
    exact=[]
    for path in authenticated_streams(control):
        ref=line_records(control,path.name)
        require(ref==line_records(run,path.name),f"observer changed prior stream {path.name}")
        exact.append(path.name)
    for wave in range(6):
        path=Path("solo" if wave<3 else "grouped")/f"{wave%3}.json"
        require(json.loads((run/path).read_text())==json.loads((control/path).read_text()),"observer wire changed")
    for rank in (0,1):
        for wave in range(6):
            for stem in ("consumer","substitution"):
                name=f"dense-qkvz-{stem}-rank{rank}-wave{wave}.json"
                require(json.loads((run/"observations"/name).read_bytes())==
                        json.loads((control/"observations"/name).read_bytes()),"observer changed sealed QKVZ arm")
    traces={}
    for rank in (0,1):
        traces[rank]={kind:summarize(line_records(run,f"{stem}-rank-{rank}.jsonl"),stages,rank)
                      for kind,stem,stages in (("HC","mlp-family-layer2",HC),("MoE","layer2-moe",MOE))}
    return dict(observer_on=run.name,observer_off=control.name,upstream=frozen.name,
                unchanged_existing_streams=sorted(exact),unchanged_full_wires=6,
                unchanged_qkvz_receipts=24,matched=traces,upstream_ranks=result["ranks"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("run","control","frozen"):p.add_argument(name,type=Path)
    a=p.parse_args();print(json.dumps(assess(a.run,a.control,a.frozen),indent=2))
