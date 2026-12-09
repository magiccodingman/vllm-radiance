"""Scoped causal test with pre-certified checkpoint BF16 output words."""
from functools import lru_cache
from hashlib import sha256
import io
import json
from pathlib import Path

import torch
from vllm.radiance_qsa_backend import _SCOPE, live_graph_boundary

OFFSETS = (622, 880, 1137)


@lru_cache(maxsize=1)
def load_oracle():
    with Path("/ie026-ple-oracle.pt").open("rb") as stream:
        raw = stream.read(640 * 1024 + 1)
    if len(raw) > 640 * 1024 or sha256(raw).hexdigest() != "ec5064afb6cd4fbe9f2c0ed20ef8b60c1ad68e10344025d1f88b93d4e1b9e0db":
        raise ValueError("PLE causal fixture failed size or authentication check")
    return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)


@live_graph_boundary
def replace_rows(embeddings, kv):
    scope = _SCOPE.get()
    if scope is None:
        return
    _, focal, packed, _ = scope
    rank = torch.distributed.get_rank()
    first, expected_input, expected_stock, reference = load_oracle()[(rank, packed)]
    if (focal.start != first or focal.stop - first != 1424 or torch.cuda.is_current_stream_capturing()
            or embeddings.shape != (packed, 2048) or kv.shape != (packed, 10240)
            or embeddings.dtype != torch.bfloat16 or kv.dtype != torch.bfloat16):
        raise ValueError("PLE causal operation did not match the sealed descriptor")
    ids = torch.tensor([first + i for i in OFFSETS], device=kv.device)
    operand = embeddings.index_select(0, ids).cpu()
    output = kv.index_select(0, ids).cpu()
    if (not torch.equal(operand.view(torch.int16), expected_input.view(torch.int16))
            or not torch.equal(output.view(torch.int16), expected_stock.view(torch.int16))):
        raise ValueError("PLE causal operands or stock outputs changed")
    kv.index_copy_(0, ids, reference.to(device=kv.device))
    path = Path(f"/width-layer-captures/ple-causal-rank{rank}.jsonl")
    with path.open("a") as stream:
        print(json.dumps(dict(rank=rank, packed=packed, offsets=OFFSETS, applied=True)), file=stream)
