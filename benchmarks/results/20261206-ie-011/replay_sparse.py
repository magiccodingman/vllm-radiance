"""Replay sparse attention on compacted, seal-checked native FP8 operands."""
import hashlib
import json
from pathlib import Path
import sys
import torch
from vllm.platforms import current_platform
from vllm.models.qwen4_exp.amd.ops.qsa import qsa_sparse_paged_attention as apply
from qwen_r9700_lab.linear_policy_evidence import warm_gpu_median_ms

rank=int(sys.argv[1])
def load(lane):
    root=Path("/source")/lane/"captures"
    stem=f"deferred-rank-{rank}"
    meta={t["stage"]:t for t in map(json.loads,(root/(stem+".jsonl")).read_text().splitlines())}
    def tensor(stage,dtype):
        packet_stem=stem
        packet_meta=meta
        if stage in ("qsa-kv-keys","qsa-kv-values"):
            packet_stem=f"kv-{stage.removeprefix('qsa-kv-')}-rank-{rank}"
            packet_meta={v["stage"]:v for v in map(json.loads,(root/(packet_stem+".jsonl")).read_text().splitlines())}
        row=packet_meta[stage]
        blob=(root/(packet_stem+"-"+stage+".bin")).read_bytes()
        assert len(blob)==row["bytes"] and hashlib.sha256(blob).hexdigest()==row["sha256"]
        return torch.frombuffer(bytearray(blob),dtype=dtype).reshape(row["shape"])
    vals={k:tensor("qsa-kv-"+k,dtype) for k,dtype in (("keys",torch.uint8),("values",torch.uint8),
                                                      ("valid",torch.uint8),("indices",torch.int32),
                                                      ("query",torch.bfloat16))}
    vals["native"]=tensor("qsa-layer-3:attention-core",torch.bfloat16)
    vals["rows"]=meta["qsa-kv-query"]["rows"]
    vals["owner"]=meta["qsa-kv-query"]["row"]
    vals["page"]=meta["qsa-kv-indices"]["page_size"]
    return vals

target,verifier=map(load,("target","width-three"))
def invoke(v, rows, owner, profile=None, permute=False, corrupt=False):
    keys,values=v["keys"].cuda(),v["values"].cuda()
    kvheads,dim=keys.shape[1:]
    width=keys.shape[0]
    assert 0<=owner<rows<=1418 and width<=v["page"] and v["page"]<=2176
    dtype=current_platform.fp8_dtype()
    page=v["page"]
    def physical(x):
        raw=torch.zeros((1,page,kvheads,dim),dtype=torch.uint8,device="cuda")
        raw[0,:width].copy_(x)
        return raw.view(dtype)
    if corrupt:
        values=torch.zeros_like(values)
    k_cache,v_cache=physical(keys),physical(values)
    indices=torch.where(v["valid"].bool(),torch.arange(width,dtype=torch.int32),-1).cuda()
    # Change every unused peer's request mapping. Owner row stays identical.
    peers=torch.full((rows,),1 if permute else 0,dtype=torch.int32,device="cuda")
    peers[owner]=0
    table=torch.zeros((2,1),dtype=torch.int32,device="cuda")
    q=torch.zeros((rows,*v["query"].shape),dtype=torch.bfloat16,device="cuda")
    q[owner].copy_(v["query"])
    topk=torch.full((rows,width),-1,dtype=torch.int32,device="cuda")
    topk[owner].copy_(indices)
    out=torch.empty_like(q)
    def run():
        return apply(q,k_cache,v_cache,topk,table,peers,out,profile_base_programs=profile)
    y=run()[owner].clone()
    elapsed=warm_gpu_median_ms(run)
    return y.cpu(),elapsed

outputs={}
for name,v in (("target",target),("verifier",verifier)):
    q,elapsed=invoke(v,v["rows"],v["owner"])
    outputs[name]={"exact_native":torch.equal(q,v["native"]),"warm_gpu_ms":elapsed}
ref_geometry=target["rows"]*target["keys"].shape[1]
for name, profile in (("target_operands_small_profile", None),
                      ("target_operands_wide_profile", ref_geometry)):
    out,elapsed=invoke(target,verifier["rows"],verifier["owner"],profile)
    outputs[name]={"exact_target":torch.equal(out,target["native"]),
                   "target_delta_elements":int((out!=target["native"]).sum()),
                   "warm_gpu_ms":elapsed}

for name,rows,owner,permute,corrupt in (("forced_profile",verifier["rows"],verifier["owner"],False,False),
                                        ("one_owner_profile",1,0,False,False),
                                        ("changed_peer_mapping",verifier["rows"],verifier["owner"],True,False),
                                        ("zeroed_v_negative",verifier["rows"],verifier["owner"],False,True)):
    q,elapsed=invoke(verifier,rows,owner,ref_geometry,permute,corrupt)
    outputs[name]={"exact_target":torch.equal(q,target["native"]),"warm_gpu_ms":elapsed,
                   "target_delta_elements":int((q!=target["native"]).sum())}
print(json.dumps({"rank":rank,"geometry":[target["rows"],verifier["rows"]],
    "owner_rows":[target["owner"],verifier["owner"]],"page_size":target["page"],
    "keys_shape":list(target["keys"].shape),"matched_bytes":{k:torch.equal(target[k],verifier[k])
    for k in ("query","keys","values","valid","indices")},"outputs":outputs},indent=2))
