from pathlib import Path
from types import SimpleNamespace
import torch
from vllm.v1.worker.gpu.peer_head import check_slot
src = Path("/probe/model.py").read_text()
ops = [x.strip() for x in src.splitlines() if x.strip().startswith(("self._stamp", "self._marks["))]
assert len(ops)==6
exec("def capture(self,positions,block_input,attn_out,mlp_out):\n    "+"\n    ".join(ops))
sites = {k: SimpleNamespace(_stamp=torch.zeros(8,dtype=torch.long),_marks=torch.zeros(4,8,2048,dtype=torch.bfloat16)) for k in (0,1,2,3,5,7,11,15,19)}
v=sites[0]
for n in (6144,9,8,7,4,3,2,1):
    pos=torch.arange(n)+436
    x=torch.arange(n,dtype=torch.bfloat16)[:,None].expand(-1,2048)
    for p in (pos,torch.stack((pos,pos+40,pos+20),1).T):
        capture(v,p,x,x+1,x+2)
        assert v._stamp.tolist()==pos[:8].tolist()+[-1]*max(0,8-n)
        for j,t in enumerate((x,x+1,x,x+2)):
            assert torch.equal(v._marks[j,:n],t[:8])
for v in sites.values():
    v._stamp.copy_(torch.arange(8)+436)
check_slot(4,[0,4,7,7],1,2,sites,440)
def reject(index,owner):
    try: check_slot(index,[0,4,7,7],owner,2,sites,436+index)
    except ValueError: return
    raise AssertionError("accepted invalid slot")
for pair in ((-1,0),(4,0),(7,1),(8,1),(4,2)): reject(*pair)
v._stamp[4].fill_(-1)
reject(4,1)
print("axis, copies, partial, stale, owner and padding passed",flush=True)
# CPU-only import check. Real device discovery requires the guarded launch.
torch.cuda.get_device_properties=lambda *a,**kw: SimpleNamespace(gcnArchName="gfx1201",major=12,minor=0)
from vllm.models.qwen4_exp.amd import model
from vllm.v1.worker.gpu import model_runner
print("imports passed")
