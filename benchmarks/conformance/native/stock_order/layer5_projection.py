"""Capture only the marked layer-5 GDN projection row on each rank."""
from focal_gdn import ROOT, coordinate, observe


def record(layer, stage, tensor):
    coord = coordinate()
    if coord is None:
        return
    label, _, row = coord
    if not 0 <= row < tensor.shape[0] or tensor.ndim != 2:
        raise ValueError("unexpected layer-5 projection row geometry")
    value = tensor[row].detach().cpu().contiguous()
    observe(coord, stage, value, prefix=layer.prefix, shape=list(tensor.shape),
            strides=list(tensor.stride()), dtype=str(tensor.dtype),
            reduce_results=layer.reduce_results, tp_size=layer.tp_size,
            backend=type(layer.quant_method).__name__)
    import torch
    rank = torch.distributed.get_rank()
    if label in ("solo-candidate0-trace", "mixed-candidate0-trace"):
        path = ROOT / f"layer5-{label}-{stage}-{rank}.bin"
        with path.open("xb") as f:
            f.write(value.view(torch.uint8).numpy().tobytes())
