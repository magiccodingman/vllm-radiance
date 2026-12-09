"""Replay one private, authenticated grouped normalization fixture on gfx1201."""
import argparse
import json
from pathlib import Path

import torch

from qsa_exact_operation_panel import digest
from verifier_projection_panel import capture_projection_graph


def compare(left, right):
    a, b = left.cpu().contiguous(), right.cpu().contiguous()
    return dict(changed_words=int((a.view(torch.int16) != b.view(torch.int16)).sum()),
                max_abs=(a.float()-b.float()).abs().max().item())


def assess(path, journal, device):

    if path.stat().st_mode & 0o077 or not 0 < path.stat().st_size < 6 * 1024**2:
        raise ValueError("normalization fixture custody failed")
    fixture = torch.load(path, weights_only=True, map_location="cpu")
    _, replay = map(json.loads, journal.read_text().splitlines())
    x, y, w = (fixture[key] for key in ("inputs", "output", "weight"))
    groups, eps = fixture["groups"], fixture["eps"]
    if (x.shape[0] != 37 or x.shape != y.shape or tuple(x.stride()) != fixture["input_stride"]
            or x.shape[1] % groups or replay["stage"] != "replay"):
        raise ValueError("normalization fixture metadata changed")
    for key, value in (("input",x),("norm",y)):
        if [digest(value[i]) for i in (0,36)] != replay["layer_rows"][f"hc1-mix-{key}"]:
            raise ValueError("normalization fixture differs from prior row witnesses")
    inner = x.shape[1] // groups
    xf = x.float().reshape(37, groups, inner)
    wf = w.float().reshape(-1, inner)
    normalized = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    ref = (normalized + normalized * wf).reshape_as(x).bfloat16()
    summary = dict(shape=list(x.shape), stride=list(x.stride()), groups=groups, eps=eps,
                   weight_sha256=digest(w), input_sha256=digest(x), serving_sha256=digest(y),
                   nonfinite={name: int((~value.isfinite()).sum()) for name, value in
                              (("input", x), ("weight", w), ("serving", y), ("reference", ref))},
                   input_nan=int(x.isnan().sum()), input_inf=int(x.isinf().sum()),
                   poisoned_groups=int((~xf.isfinite()).any(-1).sum()),
                   groups_total=xf.shape[0]*xf.shape[1],
                   nan_mask_exact=torch.equal(y.isnan(), ref.isnan()),
                   nonfinite_mask_exact=torch.equal(~y.isfinite(), ~ref.isfinite()))
    if any(summary["nonfinite"].values()) or device is None:
        return summary
    from vllm.models.qwen4_exp.amd.ops.hc import grouped_gemma_rmsnorm

    torch.cuda.set_device(device)
    if not torch.cuda.get_device_properties(device).gcnArchName.startswith("gfx1201"):
        raise ValueError("fixture requires a physical gfx1201")
    gpu, weights = x.cuda(), w.cuda()

    def project(value):
        return grouped_gemma_rmsnorm(value, weights, eps, groups)

    eager = project(gpu)
    graph, staged, result = capture_projection_graph(gpu.clone(), project, None)
    graph.replay()
    original = compare(result, eager)
    staged.copy_(gpu.flip(0))
    graph.replay()
    reordered = compare(result.flip(0), eager)
    staged.copy_(gpu)
    graph.replay()
    restored = compare(result, eager)
    return dict(summary, eager_sha256=digest(eager),
                independent_sha256=digest(ref), serving_vs_eager=compare(y,eager),
                eager_vs_independent=compare(eager,ref),
                same_rows={name:digest(value[0])==digest(value[36])
                           for name,value in (("input",x),("serving",y),("eager",eager),("independent",ref))},
                graph_vs_eager=dict(original=original,reordered=reordered,restored=restored))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("journal", type=Path)
    parser.add_argument("device", type=int, nargs="?")
    args = parser.parse_args()
    print(json.dumps(assess(args.fixture,args.journal,args.device),indent=2,allow_nan=False))
