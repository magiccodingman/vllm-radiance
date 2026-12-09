"""Stage prepared HC, GDN and shared-gate kernels in a bounded eager lane."""
from pathlib import Path
import sys

from install_expanded_window import patch


def install(root):
    patch(root / "model_runner.py", (
        ('                        if "cmpl-ie004-" not in request:',
         '                        if "cmpl-ie004-" not in request and "cmpl-ie023-" not in request:'),
    ))
    patch(root / "experimental_hc.py", (
        ('    if not routing_token() or len(x) == 1:',
         '''    from natural_projection_scope import selected
    native = selected(len(x))
    if (not native and not routing_token()) or len(x) == 1:'''),
        ('    if enabled():\n        from vllm.forward_context',
         '''    if native:
        from natural_projection_scope import replace_rows
        return replace_rows(x, native, lambda: lowrank.clone(), lambda values: project(values, w[:256]))
    if enabled():
        from vllm.forward_context'''),
        ('    ctx = get_forward_context()\n    if not hasattr(ctx, "ie017_coordinate"):',
         '''    ctx = get_forward_context()
    from natural_projection_scope import initialize
    initialize(positions)
    if not hasattr(ctx, "ie017_coordinate"):'''),
    ))
    patch(root / "gdn_family_probe.py", (
        ("    if identifier is None or coord is None:\n        return stock()", '''    if identifier is None:
        return stock()
    from natural_projection_scope import replace_rows, selected
    native = selected(len(x))
    if native:
        rank = torch.distributed.get_rank()
        manifest = json.loads((ROOT / "ie021-qualified.json").read_text())
        site = manifest.get(str(identifier), {}).get(str(rank))
        if site is None or family_descriptor(layer, x, bias) != site["descriptor"]:
            raise ValueError("unqualified natural GDN descriptor")
        return replace_rows(x, native, stock, lambda values: project(values, layer.weight))
    if coord is None:
        return stock()'''),
    ))
    patch(root / "shared_gate_family.py", (
        ('    if coord is None or site is None:\n        return layer(x)\n    arm, _, row = coord',
         '''    from natural_projection_scope import replace_rows, selected
    native = selected(len(x))
    if site is None or (coord is None and not native):
        return layer(x)'''),
        ('    manifest = ROOT / "ie022-shared-qualified.json"\n    if manifest.is_file() and arm in ACTIVE:',
         '''    manifest = ROOT / "ie022-shared-qualified.json"
    if native:
        validated = json.loads(manifest.read_text()).get(str(site), {}).get(str(rank))
        if not supported or validated is None or validated["descriptor"] != descriptor:
            raise ValueError("unqualified natural shared descriptor")
        result = replace_rows(x, native, lambda: layer(x)[0], lambda values: project_shared_gate(values, layer.weight))
        return result, None
    arm, _, row = coord
    if manifest.is_file() and arm in ACTIVE:'''),
    ))


if __name__ == "__main__":
    install(Path(sys.argv[1]))
