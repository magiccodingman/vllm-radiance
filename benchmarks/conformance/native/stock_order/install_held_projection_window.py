"""Apply both qualified projection families across an owned forced verifier window."""
from pathlib import Path
import sys

from install_expanded_window import patch
from install_layer4_hc_observer import install as install_focal


def install(root):
    install_focal(root, candidate=True, shared_family=True, hc_family=True)
    patch(root / "experimental_hc.py", (
        ("    from focal_gdn import coordinate\n    coord = coordinate()", '''    from vllm.forward_context import get_forward_context
    ctx = get_forward_context()
    native = getattr(ctx, "ie024_window_index", None)'''),
        ('''                     and coord is not None and coord[0] == "held-width3")''',
         '''                     and native is not None)'''),
        ('''        row = coord[2]
        if len(x) != 8 or not 0 <= row < len(x):''',
         '''        if len(x) not in (4, 8) or ctx.ie024_window_last_row >= len(x):'''),
        ('''        output[row].copy_(project(x[row:row + 1], w[:256])[0])''',
         '''        output.index_copy_(0, native, project(x.index_select(0, native), w[:256]))'''),
        ('''role=role, rows=len(x), focal_row=row''',
         '''role=role, rows=len(x), positions=ctx.ie024_window_positions'''),
        ('''            lower, upper = window()''',
         '''            lower, upper = window()
            marker = ROOT / "ie024-held-window.json"
            if label == "held-width3" and marker.is_file():
                import torch

                first, last = json.loads(marker.read_text())
                if type(first) is not int or type(last) is not int or not 0 <= first <= last <= first + 31:
                    raise ValueError("held-out projection span exceeds the guarded window")
                scope = ((pos >= first) & (pos <= last)).nonzero().flatten().tolist()
                owned = [row for row in scope if row in rows and exact_native_id(rows[row], owner)]
                if owned:
                    ctx.ie024_window_index = torch.tensor(owned, device=pos.device, dtype=torch.long)
                    ctx.ie024_window_positions = [int(pos[index]) for index in owned]
                    ctx.ie024_window_last_row = owned[-1]'''),
    ))
    patch(root / "shared_gate_family.py", (
        ('''    coord = coordinate()
    site = SITE.search(layer.prefix)
    if coord is None or site is None:''',
         '''    from vllm.forward_context import get_forward_context

    ctx = get_forward_context()
    native = getattr(ctx, "ie024_window_index", None)
    coord = coordinate()
    site = SITE.search(layer.prefix)
    if (coord is None and native is None) or site is None:'''),
        ('''    arm, _, row = coord''',
         '''    arm, _, row = coord if coord is not None else (None, None, None)'''),
        ('''    if coord[0] == "held-width3":''', '''    if native is not None:'''),
        ('''                len(x) != 8 or not 0 <= row < len(x)):''',
         '''                len(x) not in (4, 8) or ctx.ie024_window_last_row >= len(x)):'''),
        ('''        output[row].copy_(project_shared_gate(x[row:row + 1], layer.weight)[0])''',
         '''        output.index_copy_(0, native, project_shared_gate(x.index_select(0, native), layer.weight))'''),
        ('''rows=len(x), focal_row=row''',
         '''rows=len(x), positions=ctx.ie024_window_positions'''),
    ))


if __name__ == "__main__":
    install(Path(sys.argv[1]))
