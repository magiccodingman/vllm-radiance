"""Adapt the IE-016 native selector probe to the sealed eager prefill witness."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path


class SelectorReceipt:
    def __init__(self, candidate):
        self.values = {}
        self.candidate = candidate

    def record(self, request, stage, value, *, row, geometry, dtype):
        import torch

        name = stage.removeprefix("selector:")
        if name in self.values or value.numel() * value.element_size() > 1024**2:
            raise ValueError("duplicate or oversized selector stage")
        self.values[name] = value.detach().contiguous().to(device="cpu", copy=True)
        if name != "selected":
            return
        visible = int(self.values["visible"].item())
        if not 0 < visible <= self.ie016_metadata["columns"]:
            raise ValueError("invalid visible compressed key count")
        fingerprints = {}
        for key in ("query", "key-bytes", "scores", "blocks", "selected"):
            tensor = self.values[key]
            if key in ("key-bytes", "scores"):
                tensor = tensor[:visible]
            payload = tensor.contiguous().view(torch.uint8).numpy().tobytes()
            fingerprints[key] = sha256(payload).hexdigest()
        rank = torch.distributed.get_rank()
        if os.getenv("RADIANCE_QSA_COMPRESSED_KEY_GROUPS") == "1":
            keys = self.values["key-bytes"][:visible]
            if keys.ndim != 2 or not 0 < visible <= 32768:
                raise ValueError("unexpected visible compressed-key matrix")
            raw = keys.contiguous().view(torch.uint8).numpy()
            groups = [sha256(row.tobytes()).hexdigest() for row in raw]
            group_path = Path(f"/width-layer-captures/qsa-compressed-groups-rank{rank}.jsonl")
            with group_path.open("a") as out:
                print(json.dumps(dict(owner=request, position=int(self.values["position"].item()),
                                      visible=visible, group_sha256=groups)), file=out)
        if os.getenv("RADIANCE_QSA_CUTOFF_MARGIN") == "1":
            from qwen_r9700_lab.invariance_screen import selector_cutoff_margin

            scores = self.values["scores"][:visible].flatten().tolist()
            selected = [index for index in self.values["blocks"].flatten().tolist() if index >= 0]
            margin = selector_cutoff_margin(scores, selected, group_budget=self.ie016_metadata["block_topk"])
            margin_path = Path(f"/width-layer-captures/qsa-cutoff-margin-rank{rank}.jsonl")
            with margin_path.open("a") as out:
                print(json.dumps(dict(owner=request, position=int(self.values["position"].item()),
                                      visible=visible, budget=self.ie016_metadata["block_topk"],
                                      fingerprints=fingerprints, **margin)), file=out)
        path = Path(f"/width-layer-captures/ie024-selector-prefill-rank{rank}.jsonl")
        with path.open("a") as out:
            print(json.dumps(dict(owner=request, physical_row=row,
                                  position=int(self.values["position"].item()),
                                  visible=visible, shapes=self.ie016_metadata,
                                  q_only_candidate=self.candidate,
                                  fingerprints=fingerprints)), file=out)


def selector_layer():
    return int(os.getenv("RADIANCE_QSA_SELECTOR_PREFILL_LAYER", "7"))


def capture(*, focal_position=10974):
    from vllm.forward_context import get_forward_context

    context = get_forward_context()
    rows = getattr(context, "radiance_gdn_prefill_rows", None)
    if not rows:
        return None
    counts = Counter(owner for owner, _ in rows.values())
    matches = [(row, owner) for row, (owner, pos) in rows.items()
               if pos == focal_position and counts[owner] == 1424]
    if len(matches) != 1:
        return None
    (row, owner), = matches
    return SelectorReceipt(getattr(context, "radiance_ie024_prefill_q_only", False)), owner, row, None



def capture_projection(indexer, hidden, q, k):
    from graph_layer_receipt import capture_prefill_boundary

    root = Path("/width-layer-captures")
    for name, value in (("input", hidden), ("raw-q", q), ("raw-k", k)):
        capture_prefill_boundary(7, name, value, root, "selector-raw")

    import os

    if os.getenv("RADIANCE_IE024_BLOCK7_Q_PERMUTE") == "1":
        scope = capture()
        if scope is not None:
            _, owner, row, _ = scope
            compare_packed_permutation(indexer, hidden, q, k, row, owner, root)

    if os.getenv("RADIANCE_IE024_BLOCK7_Q_ORACLE") == "1":
        scope = capture()
        if scope is not None:
            _, owner, row, _ = scope
            compare_projection(indexer, hidden, q, k, row, owner, root)


def compare_projection(indexer, hidden, q, k, row, owner, root):
    import torch
    from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant

    layer = indexer.index_qk_proj
    weight = layer.weight
    if (tuple(hidden.shape) not in ((2846, 2048), (2853, 2048))
            or tuple(weight.shape) != (640, 2048) or layer.bias is not None
            or type(layer.quant_method).__name__ != "UnquantizedLinearMethod"
            or hidden.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
            or q.shape[-1] != 512 or k.shape[-1] != 128):
        raise ValueError("one-row oracle does not match the qualified witness descriptor")

    focal = hidden[row:row + 1].contiguous()
    native, _ = layer(focal)
    invariant = linear_batch_invariant(focal, weight)
    reference = (focal.detach().cpu().double() @ weight.detach().cpu().double().T).to(torch.bfloat16)
    operators = {"stock_packed": torch.cat((q[row:row + 1], k[row:row + 1]), dim=-1),
                 "stock_single": native, "invariant_single": invariant, "fp64_bf16": reference}
    fingerprints = {}
    deltas = {}
    for label, value in operators.items():
        payload = value.detach().cpu().contiguous()
        fingerprints[label] = {
            name: sha256(part.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            for name, part in zip(("q", "k"), payload.split((512, 128), dim=-1), strict=True)
        }
        deltas[label] = int((payload[:, :512] != reference[:, :512]).sum().item())

    rank = torch.distributed.get_rank()
    with (root / f"ie024-selector-oracle-rank{rank}.jsonl").open("a") as out:
        print(json.dumps(dict(owner=owner, position=10974, physical_row=row, packed_rows=hidden.shape[0],
                              q_elements_different_to_fp64=deltas, fingerprints=fingerprints)), file=out)

def compare_packed_permutation(indexer, hidden, q, k, row, owner, root):
    import torch

    layer = indexer.index_qk_proj
    if (tuple(hidden.shape) not in ((2846, 2048), (2853, 2048))
            or tuple(layer.weight.shape) != (640, 2048)
            or hidden.dtype != torch.bfloat16 or layer.weight.dtype != torch.bfloat16
            or not hidden.is_contiguous() or layer.bias is not None
            or hidden.numel() * hidden.element_size() > 16 * 1024 * 1024):
        raise ValueError("packed projection permutation violated the fixture geometry or memory bound")
    if row not in (94, 1516):
        raise ValueError("packed projection did not reach an observed physical row")

    scratch = hidden.clone()
    stock = torch.cat((q[row], k[row]), dim=-1)
    replay, _ = layer(scratch)
    if not torch.equal(replay[row], stock):
        raise ValueError("unpermuted stock clone did not reproduce the native projection")
    rows = []
    for dst in (94, 108, 1502, 1516):
        scratch[dst].copy_(hidden[row])
        scratch[row].copy_(hidden[dst])
        moved, _ = layer(scratch)
        output = moved[dst]
        rows.append(dict(row=dst, tile_offset=dst % 64,
                         q_sha256=sha256(output[:512].detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest(),
                         q_different=int((output[:512] != stock[:512]).sum().item()),
                         k_exact=torch.equal(output[512:], stock[512:])))
        scratch[dst].copy_(hidden[dst])
        scratch[row].copy_(hidden[row])
    rank = torch.distributed.get_rank()
    path = root / f"ie024-selector-permutation-rank{rank}.jsonl"
    with path.open("a") as out:
        print(json.dumps(dict(owner=owner, position=10974, native_row=row,
                              packed_rows=hidden.shape[0], clone_exact=True, moves=rows)), file=out)
