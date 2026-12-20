import importlib.metadata
import json
import torch
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
result={"vllm":importlib.metadata.version("vllm"),"torch":torch.__version__,"hip":torch.version.hip,
        "device":torch.cuda.get_device_properties(0).gcnArchName,
        "compiled_arches":torch._C._cuda_getArchFlags(),"cases":[]}
x=torch.ones((8,2048),dtype=torch.bfloat16,device="cuda")
w=torch.ones((2048,2048),dtype=torch.bfloat16,device="cuda")
torch.cuda.synchronize()
for name, f, rows in (("torch-library",torch.nn.functional.linear,2),
                      ("vllm-skinny",rocm_unquantized_gemm_impl,2),
                      ("vllm-skinny",rocm_unquantized_gemm_impl,8)):
    entry={"path":name,"rows":rows}
    try:
        y=f(x[:rows],w)
        torch.cuda.synchronize()
        entry["expected_exact"]=bool((y==2048).all().item())
    except Exception as exc:
        entry["error"]=str(exc).splitlines()[0]
    result["cases"].append(entry)
print(json.dumps(result,indent=2))
