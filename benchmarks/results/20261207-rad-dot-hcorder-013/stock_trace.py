"""One-operation ROCm trace around the native projection call."""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path("/width-layer-captures")


def trace_linear(linear, x):
    from vllm.forward_context import get_forward_context

    context = get_forward_context()
    event = getattr(context, "radiance_hc_event", None)
    if event is None or event[0] not in ("solo-trace", "mixed-trace"):
        return linear(x)

    import torch
    from torch.profiler import ProfilerActivity, profile, record_function
    from vllm.model_executor.layers import utils
    from vllm.model_executor.layers import linear as linear_source

    label, owner, row, position, token = event
    rank = torch.distributed.get_rank()
    if row != 0 or position != 12298 or x.shape != (1 if label == "solo-trace" else 1418, 8192):
        raise ValueError("stock trace geometry mismatch")
    stem = ROOT / f"stock-{label}-rank{rank}"
    torch.cuda.synchronize(x.device)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
        with record_function("radiance_stock_hc_down"):
            output = linear(x)
        torch.cuda.synchronize(x.device)
    profiler.export_chrome_trace(str(stem.with_suffix(".json")))
    func = linear.quant_method._gemm_impl
    event_receipt = {
        "label": label, "rank": rank, "owner": owner, "position": position, "token": token,
        "shape": list(x.shape), "strides": list(x.stride()),
        "method": type(linear.quant_method).__name__,
        "bound_gemm": f"{getattr(func, '__module__', '')}.{getattr(func, '__name__', '')}",
        "source_sha256": {obj.__name__: sha256(Path(obj.__file__).read_bytes()).hexdigest()
                          for obj in (utils, linear_source)},
        "kernels": [{"name": e.name, "device": e.device_index}
                    for e in profiler.events() if str(e.device_type).endswith("CUDA")],
    }
    with stem.with_suffix(".metadata").open("x") as stream:
        json.dump(event_receipt, stream, indent=2)
        stream.write("\n")
    return output


def save_indices(label, rank, normalized, weight, native, solo, reference):
    if label not in ("solo-trace", "mixed-trace"):
        return
    from replay_gemm import raw

    ids = (213, 236)
    stem = ROOT / f"indices-{label}-rank{rank}"
    data = {
        "indices": ids, "dtype": str(weight.dtype), "k": weight.shape[1],
        "native": [float(native[i]) for i in ids], "solo": [float(solo[i]) for i in ids],
        "reference_fp64": [float(reference[i]) for i in ids],
        "operands": {},
    }
    for name, operand in (("activation", normalized[0]), *((f"weight-{i}", weight[i]) for i in ids)):
        exact = raw(operand)
        with (ROOT / f"{stem.name}-{name}.bin").open("xb") as stream:
            stream.write(exact)
        data["operands"][name] = sha256(exact).hexdigest()
    with stem.with_suffix(".json").open("x") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")
