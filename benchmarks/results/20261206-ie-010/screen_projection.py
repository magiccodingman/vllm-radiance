import json
import sys
from pathlib import Path
import torch
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl as stock
from qwen_r9700_lab.frozen_projection_replay import load_capture, fingerprint
from qwen_r9700_lab.linear_policy_evidence import fp64_bf16_reference, warm_gpu_median_ms

rank = int(sys.argv[1])
left, right = [load_capture(Path(f"/frames/{mode}-{rank}.pt"))
               for mode in ("target", "width-three")]
old = json.loads(Path("/radiance/benchmarks/results/20261206-ie-008/frozen-projections.json").read_text())
result = {"rank": rank, "roles": {}}
for role in ("output", "qkv"):
    a, b = left[role], right[role]
    assert torch.equal(a["weight"], b["weight"])
    x, y, w = a["input"].cuda(), b["input"].cuda(), a["weight"].cuda()
    j, k = a["row"], b["row"]
    assert x.shape == (1418, 2048) and y.shape == (2834, 2048)
    base, candidate = stock(x, w)[j].clone(), stock(y, w)[k].clone()
    stock_sha = [fingerprint(v) for v in (base,candidate)]
    assert stock_sha == old["ranks"][rank][role]["native_sha256"]
    fixed = y.clone()
    fixed[k].copy_(x[j])
    perm = torch.cat((fixed[1417:],fixed[:1417]))
    kp = (k+1417)%2834
    assert torch.equal(perm[kp],x[j])
    fp64 = fp64_bf16_reference(x[j], w).to(x.device)
    lengths = (1,2,5,8)
    diffs = {}
    for m in lengths:
        shape = torch.cat((x[j:j+1],y[:m-1]))
        diffs[m] = {"stock_delta": int((stock(shape,w)[0]!=base).sum()), "fp64_delta": int((stock(shape,w)[0]!=fp64).sum())}
    result["roles"][role] = {
        "stock_hashes_verified": True, "owner_row_indices":[j,k,kp],
        "native_owner_input_equal": bool(torch.equal(x[j],y[k])),
        "fixed_verifier_delta": int((stock(fixed,w)[k]!=base).sum()),
        "swapped_peer_delta": int((stock(perm,w)[kp]!=base).sum()),
        "stock_fp64_delta":int((base!=fp64).sum()),
        "warm_gpu_ms": [warm_gpu_median_ms(lambda: stock(z,w)) for z in (x,fixed)],
        "small_geometry":diffs,
    }
print(json.dumps(result,indent=2))
