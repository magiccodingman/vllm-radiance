"""Owner-bound telemetry for one eager HC call. No returned tensor is changed."""
from hashlib import sha256
import json
from pathlib import Path

MARKER = Path("/width-layer-captures/hc-active")
POSITION = 12298


def begin(context, positions, tokens):
    if not MARKER.is_file() or tokens is None:
        return
    from qwen_r9700_lab.natural_telemetry import exact_native_id

    label, owner = MARKER.read_text().split()
    pos = positions.reshape(-1, positions.shape[-1])[0]
    owners = context.radiance_trace_requests
    rows = (pos == POSITION).nonzero().flatten().tolist()
    matches = [(r, owners[r]) for r in rows
               if r in owners and exact_native_id(owners[r], owner)]
    if not matches:
        return
    (row, request), = matches
    context.radiance_hc_event = (label, request, row, POSITION, int(tokens.reshape(-1)[row]))


def record(boundary, tensor=None, **fields):
    from vllm.forward_context import get_forward_context
    context = get_forward_context()
    event = getattr(context, "radiance_hc_event", None)
    if event is None:
        return

    import torch

    label, request, row, position, token = event
    rank = torch.distributed.get_rank()
    info = dict(label=label, request=request, row=row, position=position,
                token=token, rank=rank, boundary=boundary, **fields)
    if tensor is not None:
        info.update(dtype=str(tensor.dtype), row_shape=list(tensor.shape[1:]),
                    batch_rows=tensor.shape[0], strides=list(tensor.stride()))
        exact = tensor[row].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        info.update(sha256=sha256(exact).hexdigest())
        if boundary in ("residual", "attention", "injection"):
            path = MARKER.parent / f"{label}-rank{rank}-{boundary}.bin"
            with path.open("xb") as stream:
                stream.write(exact)
    with (MARKER.parent / f"hc-rank{rank}.jsonl").open("a") as stream:
        print(json.dumps(info), file=stream)
