import ast
import json
from pathlib import Path
import sys

import torch
import triton
import triton.language as tl

source=Path(sys.argv[1])
tree=ast.parse(source.read_text())
names={"fixed_row_kernel","fixed_row"}
module=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[])
# Triton reads the exact original function source through inspect.
exec(compile(module,str(source),"exec"),globals())
assert torch.cuda.device_count()==1
assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]=="gfx1201"
torch.set_num_threads(1)
seed=264819
gen=torch.Generator().manual_seed(seed)
weight=(torch.randn(5120,generator=gen)*.08).to(torch.bfloat16)
x=(torch.randn(128,5120,generator=gen)*torch.logspace(-2,2,128)[:,None]).to(torch.bfloat16)
r=(torch.randn(128,5120,generator=gen)*.15).to(torch.bfloat16)
total=x.double()+r.double()
expected=(total*(total.square().mean(-1,keepdim=True)+1e-6).rsqrt()*(1+weight.double())).to(torch.bfloat16)
rows=[]
with torch.inference_mode():
    for n in (1,4,8,32,128):
        index=list(range(n))
        if n>1:
            index[0],index[-1]=index[-1],index[0]
        a,b=fixed_row(x[index].cuda(),r[index].cuda(),weight.cuda(),1e-6,True)
        mismatches = []
        for i, k in (a.cpu().view(torch.int16) != expected[index].view(torch.int16)).nonzero().tolist():
            focal = index[i]
            alone, _ = fixed_row(x[focal:focal+1].cuda(), r[focal:focal+1].cuda(), weight.cuda(), 1e-6, True)
            from decimal import Decimal, localcontext
            with localcontext() as context:
                context.prec = 100
                values = [Decimal.from_float(float(a)) + Decimal.from_float(float(b))
                          for a, b in zip(x[focal], r[focal], strict=True)]
                norm = (sum(v*v for v in values) / len(values) + Decimal("0.000001")).sqrt()
                exact = values[k] / norm * (1 + Decimal.from_float(float(weight[k])))
                gpu = Decimal.from_float(float(a[i, k].cpu()))
                cpu = Decimal.from_float(float(expected[focal,k]))
                mismatches.append(dict(source_row=focal,column=k,grouped_equals_alone=bool(a[i,k]==alone[0,k]),
                                       gpu_word=int(a[i,k].cpu().view(torch.int16)),
                                       cpu_word=int(expected[focal,k].view(torch.int16)),
                                       decimal_nearest="gpu" if abs(exact-gpu)<abs(exact-cpu) else "cpu" if abs(exact-cpu)<abs(exact-gpu) else "tie"))
        rows.append(dict(mismatches=mismatches,rows=n,focal_index=index.index(0),
                         output_word_differences=int((a.cpu().view(torch.int16)!=expected[index].view(torch.int16)).sum()),
                         residual_word_differences=int((b.cpu().view(torch.int16)!=total[index].to(torch.bfloat16).view(torch.int16)).sum())))
print(json.dumps(dict(seed=seed,width=5120,rows=rows,torch=torch.__version__,triton=triton.__version__),indent=2))
