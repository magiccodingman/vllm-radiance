"""CPU checks against serial target emission for all rejection positions."""
from itertools import product
import torch
from target_draw import pack

rows = []
for width in range(1,5):
    for flags in product([False,True], repeat=width-1):
        d = list(range(10,10+width))
        p = [99] + [x if f else -1 for x,f in zip(d,flags)]
        rows.append((d,p))
for a,b in product(rows,repeat=2):
    draws = torch.tensor(a[0]+b[0])
    props = torch.tensor(a[1]+b[1],dtype=torch.int32)
    tokens, counts = pack(draws,props,torch.tensor([0,len(a[0]),len(draws)],dtype=torch.int32))
    assert tokens.dtype == torch.int64 and counts.dtype == torch.int32
    for i,(d,p) in enumerate((a,b)):
        size = next((j+1 for j,t in enumerate(p[1:]) if t!=d[j]),len(d))
        assert counts[i].item() == size
        assert tokens[i].tolist() == d[:size]+[-1]*(4-size)
print("225 paired layouts passed")
