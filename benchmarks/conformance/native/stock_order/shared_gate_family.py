"""A fail-closed family observer for the pinned shared gate/up descriptor."""
import json
from pathlib import Path
import re
import statistics

from focal_gdn import coordinate
from moe_site_trace import capture, profile
from projection import project_shared_gate
from wmma_stock_screen import eq, measure

ROOT = Path("/width-layer-captures")
SITE = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.shared_expert\.gate_up_proj$")
SCREEN = ("solo-family-trace", "mixed-family-trace")
ACTIVE = ("solo-gate-trace", "mixed-gate-trace", "solo-gate-repeat-trace", "mixed-gate-repeat-trace")
M1 = "wvSplitK_hf_sml_<__hip_bfloat16, 32, 2, 16, 8, 2, 1>"


def digest(tensor):
    from hashlib import sha256

    return sha256(capture(tensor)).hexdigest()


def write(phase, site, arm, rank, data):
    path = ROOT / f"ie022-{phase}-{site}-{arm}-{rank}.json"
    with path.open("x") as f:
        json.dump(data, f, indent=2)


def observe(layer, x):
    import torch
    from vllm.model_executor.layers.linear import apply_flattened

    coord = coordinate()
    site = SITE.search(layer.prefix)
    if coord is None or site is None:
        return layer(x)
    arm, _, row = coord
    site = int(site[1])
    rank = torch.distributed.get_rank()
    descriptor = dict(weight=list(layer.weight.shape), strides=list(layer.weight.stride()),
                      type=str(x.dtype), weight_type=str(layer.weight.dtype),
                      partition=list(layer.output_partition_sizes),
                      method=type(layer.quant_method).__name__, bias=layer.bias is not None,
                      gather=layer.gather_output)
    supported = descriptor == dict(weight=[512, 2048], strides=[2048, 1],
        type="torch.bfloat16", weight_type="torch.bfloat16", partition=[256, 256],
        method="UnquantizedLinearMethod", bias=False, gather=False)
    def one(rows):
        return apply_flattened(lambda a: layer.quant_method.apply(layer, a, bias=None), rows)
    manifest = ROOT / "ie022-shared-qualified.json"
    if manifest.is_file() and arm in ACTIVE:
        record = json.loads(manifest.read_text()).get(str(site), {}).get(str(rank))
        if record is None:
            return layer(x)
        if not supported or record["descriptor"] != descriptor or record["weight"] != digest(layer.weight):
            raise ValueError("qualified shared projection changed descriptor")
        output, bias = layer(x)
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        candidate = project_shared_gate(x, layer.weight)
        end.record()
        exact = eq(candidate[row:row+1], one(x[row:row+1]))
        write("active", site, arm, rank, dict(exact=exact, ms=start.elapsed_time(end),
                                           rows=len(x), activation=digest(x[row])))
        if exact:
            output[row].copy_(candidate[row])
        return output, bias
    if not (ROOT / "ie022-shared-screen").is_file() or arm not in SCREEN:
        return layer(x)
    if not supported or len(x) != (1 if arm.startswith("solo") else 1418):
        write("screen", site, arm, rank, dict(descriptor=descriptor, excluded=True))
        return layer(x)
    result = layer(x)
    serial = lambda value: torch.cat([one(part) for part in value.split(1)], dim=0)
    def candidate(value):
        return project_shared_gate(value, layer.weight)

    symbols = []
    if len(x) == 1:
        for _ in range(6):
            checked, kernels = profile(lambda: one(x), x.device)
            if not eq(checked, result[0]):
                raise ValueError("profile changed shared stock M1")
            symbols = [kernel for kernel in kernels if M1 in kernel]
            if symbols:
                break
    expected = serial(x)
    actual = candidate(x)
    reverse = torch.arange(len(x) - 1, -1, -1, device=x.device)
    exact, permute = eq(actual, expected), eq(candidate(x[reverse])[reverse], actual)
    bounds = {n: eq(candidate(x[:n]), expected[:n]) for n in (1,2,31,32,33) if n <= len(x)}
    if len(x) == 1418:
        held = torch.stack([x[17], x[511], x[-1], -x[row]])
        bounds["held"] = eq(candidate(held), serial(held))
    datum = dict(exact=exact, permute=permute, bounds=bounds, symbols=symbols,
                 descriptor=descriptor, weight=digest(layer.weight), input=digest(x[row]),
                 stock=digest(result[0][row]), oracle=digest(expected[row]),
                 stock_mismatches=int((result[0].view(torch.int16) != expected.view(torch.int16)).sum()))
    if len(x) == 1418 and exact and permute and all(bounds.values()):
        datum["median_ms"] = {key: statistics.median(measure(fn)) for key, fn in (
            ("stock", lambda: layer(x)), ("candidate", lambda: candidate(x)),
            ("serial", lambda: serial(x)))}
    write("screen", site, arm, rank, datum)
    return result
