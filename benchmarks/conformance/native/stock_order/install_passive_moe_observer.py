"""Retarget the known passive MoE hook to an authenticated diagnostic row."""
from pathlib import Path
import sys

from install_expanded_window import patch


def install(root, layer, *, candidate=False, candidate_window=False, shared_family=False):
    patch(root / "model.py", (
        ('\n        if ".layers.7." in prefix:',
         f'\n        if ".layers.{layer}." in prefix:'),
        ('\n                if ".layers.7." in prefix:',
         f'\n                if ".layers.{layer}." in prefix:'),
    ))
    patch(root / "moe_runner.py", (
        ('''        if self.layer_id == 7:
            from moe_site_trace import routed
            routed(self, hidden_states, locals().get("topk_ids"), locals().get("topk_weights"), fused_out)''',
         f'''        if self.layer_id == {layer}:
            from moe_boundary_probe import trace
            trace("routed-input-local", hidden_states)
            trace("routed-ids-local", locals().get("topk_ids"))
            trace("routed-weights-local", locals().get("topk_weights"))
            trace("routed-output-local", fused_out)'''),
    ))
    patch(root / "moe_boundary_probe.py", (
        ('''    count = 1 if coord[0].startswith("solo") else 1418
    if value is not None and value.ndim >= 2 and len(value) == count:''',
         '''    if ((coord[0] in ("solo-layer23-trace", "mixed-layer23-trace", "mixed-layer23-candidate-trace")
             or coord[0].startswith("mixed-layer23-repeat-"))
            and value is not None and value.ndim >= 2
            and 0 <= coord[2] < len(value) <= 16):'''),
    ))

    if candidate_window:
        patch(root / "experimental_hc.py", (
            ('            lower, upper = window()',
             '''            lower, upper = window()
            if label in ("solo-layer23-trace", "mixed-layer23-trace", "mixed-layer23-candidate-trace"):
                scope = ((pos >= 12297) & (pos <= 12301)).nonzero().flatten().tolist()
                owned = tuple(row for row in scope if row in rows and exact_native_id(rows[row], owner))
                ctx.ie024_trace_rows = tuple((label, rows[row], row, int(pos[row])) for row in owned)
                if label == "mixed-layer23-candidate-trace":
                    ctx.ie024_shared_rows = owned'''),
            ('''    coordinate = ctx.ie017_coordinate
    if coordinate is None:''',
             '''    verifier_rows = getattr(ctx, "ie024_trace_rows", ())
    if verifier_rows:
        import torch

        rank = torch.distributed.get_rank()
        with dispatch_path(rank).open("a") as stream:
            for label, owner, row, position in verifier_rows:
                raw = value[row].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
                print(json.dumps(dict(label=label, request=owner, layer=layer, boundary=boundary,
                                      position=position, sha256=sha256(raw).hexdigest())), file=stream)
        return
    coordinate = ctx.ie017_coordinate
    if coordinate is None:'''),
        ))

    if candidate:
        patch(root / "qwen3_moe.py", (
            ('            gate_up, _ = observe(self.gate_up_proj, x)\n',
             f'''            gate_up, _ = observe(self.gate_up_proj, x)
            if ".layers.{layer}." in self.gate_up_proj.prefix:
                from moe_boundary_probe import trace
                trace("shared-gate-up-effective", gate_up)
'''),
        ))
        if candidate_window:
            patch(root / "shared_gate_family.py", (
                ('    coord = coordinate()',
                 f'''    from vllm.forward_context import get_forward_context
    context = get_forward_context()
    native = getattr(context, "ie024_shared_rows", ())
    if native and ".layers.{layer}.mlp.shared_expert.gate_up_proj" in layer.prefix:
        valid = (tuple(layer.weight.shape) == (512, 2048)
                 and tuple(layer.weight.stride()) == (2048, 1)
                 and x.dtype == layer.weight.dtype == torch.bfloat16
                 and type(layer.quant_method).__name__ == "UnquantizedLinearMethod"
                 and list(layer.output_partition_sizes) == [256, 256]
                 and layer.bias is None and not layer.gather_output
                 and len(x) in (4, 8) and max(native) < len(x))
        if not valid:
            raise ValueError("unsupported shared verifier window descriptor")
        index = torch.tensor(native, dtype=torch.long, device=x.device)
        output, bias = layer(x)
        output.index_copy_(0, index, project_shared_gate(x.index_select(0, index), layer.weight))
        rank = torch.distributed.get_rank()
        positions = [position for label, owner, row, position in context.ie024_trace_rows if row in native]
        with (ROOT / f"ie024-shared-window-rank{{rank}}.jsonl").open("a") as stream:
            print(json.dumps(dict(site={layer}, rows=len(x), positions=positions)), file=stream)
        return output, bias
    coord = coordinate()'''),
            ))
            if shared_family:
                patch(root / "shared_gate_family.py", (
                    (f'    if native and ".layers.{layer}.mlp.shared_expert.gate_up_proj" in layer.prefix:',
                     '''    matched = SITE.search(layer.prefix)
    if native and matched is not None:
        rank = torch.distributed.get_rank()
        site = int(matched[1])
        manifest = json.loads((ROOT / "ie022-shared-qualified.json").read_text())
        approved = manifest.get(str(site), {}).get(str(rank))
        if approved is None:
            return layer(x)
        descriptor = dict(weight=list(layer.weight.shape), strides=list(layer.weight.stride()),
                          type=str(x.dtype), weight_type=str(layer.weight.dtype),
                          partition=list(layer.output_partition_sizes),
                          method=type(layer.quant_method).__name__, bias=layer.bias is not None,
                          gather=layer.gather_output)
        if descriptor != approved["descriptor"]:
            raise ValueError("shared verifier family descriptor differs from qualified evidence")'''),
                    (f'dict(site={layer}, rows=len(x), positions=positions)',
                     'dict(site=site, rows=len(x), positions=positions)'),
                ))
            return
        patch(root / "shared_gate_family.py", (
            ('    def one(rows):',
             f'''    if (site == {layer} and coord[0] == "mixed-layer23-candidate-trace"):
        if not supported or len(x) != 8 or not 0 <= coord[2] < len(x):
            raise ValueError("layer-23 shared candidate saw an unsupported descriptor or geometry")
        row = coord[2]
        output, bias = layer(x)
        output[row].copy_(project_shared_gate(x[row:row + 1], layer.weight)[0])
        return output, bias

    def one(rows):'''),
        ))


if __name__ == "__main__":
    options = sys.argv[3:]
    install(Path(sys.argv[1]), int(sys.argv[2]),
            candidate="--candidate" in options, candidate_window="--window" in options,
            shared_family="--shared-family" in options)
