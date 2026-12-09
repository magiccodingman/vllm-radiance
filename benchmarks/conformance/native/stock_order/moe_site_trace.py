"""Authenticated shared and routed layer-seven MoE observations."""
from hashlib import sha256
import json
from pathlib import Path

from focal_gdn import coordinate

ROOT = Path("/width-layer-captures")
ARMS = ("solo-family-trace", "mixed-family-trace")
LAYER = ".layers.7.mlp."


def capture(tensor):
    import torch

    return tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


def profile(fn, device):
    import torch
    from torch.profiler import ProfilerActivity, profile as session

    with session(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
        value = fn()
        torch.cuda.synchronize(device)
    return value, [event.name for event in profiler.events()
                   if str(event.device_type) == "DeviceType.CUDA"]


def record(arm, rank, kind, values, metadata):
    records = {}
    for key, tensor in values.items():
        payload = capture(tensor)
        path = ROOT / f"ie022-{arm}-{rank}-{kind}-{key}.bin"
        with path.open("xb") as stream:
            stream.write(payload)
        records[key] = dict(shape=list(tensor.shape), stride=list(tensor.stride()),
                            dtype=str(tensor.dtype), sha256=sha256(payload).hexdigest())
    path = ROOT / f"ie022-{arm}-{rank}-{kind}.json"
    with path.open("x") as stream:
        json.dump(dict(metadata, tensors=records), stream, indent=2)


def shared_linear(layer, x):
    import torch
    from vllm.model_executor.layers.linear import apply_flattened

    coord = coordinate()
    if coord is None or coord[0] not in ARMS or LAYER not in layer.prefix:
        return layer(x)
    arm, _, row = coord
    rank = torch.distributed.get_rank()
    expected = 1 if arm.startswith("solo") else 1418
    if x.ndim != 2 or not 0 <= row < len(x) or len(x) != expected:
        raise ValueError("shared projection geometry changed")
    method = type(layer.quant_method).__name__
    if method != "UnquantizedLinearMethod" or layer.bias is not None or layer.gather_output:
        raise ValueError("unsupported shared gate/up descriptor")
    result, kernels = profile(lambda: layer(x), x.device)
    apply = lambda a: layer.quant_method.apply(layer, a, bias=None)
    oracle, serial_kernels = profile(lambda: apply_flattened(apply, x[row:row+1]), x.device)
    for _ in range(3):
        if serial_kernels:
            break
        again, serial_kernels = profile(lambda: apply_flattened(apply, x[row:row+1]), x.device)
        if capture(again) != capture(oracle):
            raise ValueError("serial projection profile changed arithmetic")
    record(arm, rank, "shared", dict(input=x, output=result[0], oracle=oracle,
                                     weight=layer.weight), dict(row=row, prefix=layer.prefix,
                                     method=method, stock_kernels=kernels, serial_kernels=serial_kernels,
                                     output_partition=list(layer.output_partition_sizes)))
    return result


def routed(runner, x, ids, weights, result):
    import torch

    coord = coordinate()
    if coord is None or coord[0] not in ARMS or runner.layer_id != 7:
        return
    arm, _, row = coord
    rank = torch.distributed.get_rank()
    expected = 1 if arm.startswith("solo") else 1418
    if not isinstance(result, torch.Tensor) or x.ndim != 2 or len(x) != expected or len(result) != expected:
        raise ValueError("unsupported routed expert layout")
    method = runner.routed_experts.quant_method
    kernel = method.moe_kernel
    values = dict(input=x, output=result)
    if ids is not None and weights is not None:
        values.update(ids=ids, routing=weights)
    record(arm, rank, "routed", values,
           dict(row=row, layer=runner.layer_name, method=type(method).__name__,
                kernel=type(kernel).__name__, expert_parallel=runner.moe_config.ep_size,
                weights_on_input=runner.routed_experts.apply_router_weight_on_input))


def routed_combination(runner, shared, routed_output):
    import torch

    coord = coordinate()
    if coord is None or coord[0] not in ARMS or runner.layer_id != 7:
        return
    arm, _, row = coord
    rank = torch.distributed.get_rank()
    values = {key: value for key, value in (("shared", shared), ("routed", routed_output))
              if isinstance(value, torch.Tensor)}
    if values:
        record(arm, rank, "precombine", values, dict(row=row, layer=runner.layer_name,
               routed_type=type(routed_output).__name__))
