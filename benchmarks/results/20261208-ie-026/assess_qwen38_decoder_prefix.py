"""Find the first different decoder boundary on a frozen natural MTP witness."""
import json
from pathlib import Path
import sys

from assess_qwen38_native_verifier import load_steps


def row_at(result, index):
    if result is None:
        return None
    if not isinstance(result,list) or not result:
        raise ValueError("missing active layer trace")
    if isinstance(result[0],str):
        return result[index]
    return [row_at(item,index) for item in result]


def normalized_frame(row, position):
    index=row["positions"].index(position)
    return {"embedding":row_at(row["embedding"],index),
            "layers":{int(k):row_at(v,index) for k,v in row["layers"].items()}}


def read_frames(root, mode, rank):
    file=root/"capture"/mode/f"layers-rank{rank}.jsonl"
    data=[json.loads(line) for line in file.read_text().splitlines()]
    if not data or any(r["rank"]!=rank for r in data):
        raise ValueError("layer capture missing or attached to incorrect rank")
    return {r["step"]:r for r in data}


def compare(old, live, rank):
    for mode in ("control","mtp"):
        if not json.loads((live/f"{mode}.json").read_text())["frozen_wire"]:
            raise ValueError("archived wire controls failed")
        if load_steps(old,mode,rank)!=load_steps(live,mode,rank):
            raise ValueError("layer observer changed the frozen verifier logits or hidden states")
    serial, spec=(load_steps(live,mode,rank) for mode in ("control","mtp"))
    frames=[read_frames(live,mode,rank) for mode in ("control","mtp")]
    positions={row["position"]:(step["step"],row["token"]) for step in serial for row in step["rows"]}
    result={}
    for step in spec:
        for row in step["rows"]:
            pos=row["position"]
            if pos not in positions or positions[pos][1]!=row["token"]:
                break
            if pos not in (13,14,26):
                continue
            if pos in result:
                raise ValueError("multiple eligible comparisons for the same logical row")
            left,right=(normalized_frame(f[k],pos) for f,k in zip(frames,(positions[pos][0],step["step"]),strict=True))
            if left["layers"].keys()!=right["layers"].keys():
                raise ValueError("decoder layer inventory changed across arms")
            if not left["layers"] or list(left["layers"])!=list(range(len(left["layers"]))):
                raise ValueError("recorded decoder layer inventory has a gap")
            differences=[i for i in left["layers"] if left["layers"][i]!=right["layers"][i]]
            result[pos]={"embedding_exact":left["embedding"]==right["embedding"],
                         "layer_count":len(left["layers"]),
                         "first_unequal_layer":differences[0] if differences else None,
                         "unequal_layer_count":len(differences),"verification_rows":len(step["rows"])}
    if result.keys()!={13,14,26}:
        raise ValueError("missing expected eligible focal matched rows")
    return result


if __name__=="__main__":
    old,live=map(Path,sys.argv[1:])
    print(json.dumps({rank:compare(old,live,rank) for rank in (0,1)},indent=2))
