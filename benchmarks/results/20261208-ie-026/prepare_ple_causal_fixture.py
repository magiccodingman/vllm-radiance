from pathlib import Path
import torch
from assess_ple_kv_reference import OFFSETS, checkpoint_weight, load_frames
from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection

weights=[checkpoint_weight(Path("/model"), piece, width) for piece,width in (("key",8192),("value",2048))]
cells={}
for rank in (0,1):
    for frame in load_frames(Path("/frames"),rank):
        rows=frame["embeddings"][[frame["physical"]+i for i in OFFSETS]]
        oracle=torch.cat([certify_tiled_fp64_bf16_projection(rows,w)[0] for w in weights],dim=1)
        cells[(rank,frame["packed"])]=(frame["physical"],rows,torch.cat([frame["key"],frame["value"]],dim=1),oracle)
for index in (0,1,2):
    assert torch.equal(cells[(index%2,2718)][3], cells[(index%2,2725)][3])
torch.save(cells,"/out/ple-oracle.pt")
