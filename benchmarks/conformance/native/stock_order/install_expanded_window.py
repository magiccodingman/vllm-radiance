"""Window the existing exact focal interventions without changing the default."""
from pathlib import Path
import sys

from install_layer5 import replace


def patch(path, edits):
    source = path.read_text()
    for old, new in edits:
        source = replace(source, old, new)
    compile(source, str(path), "exec")
    path.write_text(source)


def install(root):
    patch(root / "experimental_hc.py", (
        ("            for i in (pos == 12298).nonzero().flatten().tolist():",
         """            from expanded_window import window
            lower, upper = window()
            candidates = [i for i in ((pos >= lower) & (pos <= upper)).nonzero().flatten().tolist()
                          if i in rows and exact_native_id(rows[i], owner)]
            if len(candidates) > 1:
                raise ValueError("multiple focal rows require a verification-aware route")
            for i in candidates:"""),
        ("                    ctx.ie017_coordinate = (label, rows[i], i)",
         "                    ctx.ie017_coordinate = (label, rows[i], i)\n                    ctx.ie023_position = int(pos[i])"),
        ("                              position=12298, sha256=",
         "                              position=ctx.ie023_position, sha256="),
        ("    out = project(x, w[:256])",
         """    from expanded_window import clean, enabled
    from vllm.forward_context import get_forward_context
    ctx = get_forward_context()
    if enabled() and ctx.ie023_position != 12298:
        row = ctx.ie017_coordinate[2]
        out = lowrank.clone()
        candidate = project(x[row:row+1] if clean() else x, w[:256])
        out[row].copy_(candidate[0 if clean() else row])
    else:
        out = project(x, w[:256])"""),
    ))
    patch(root / "gdn_family_probe.py", (
        ("from focal_gdn import coordinate", "from focal_gdn import coordinate\nfrom expanded_window import clean, forward_size, record_position"),
        ('f"family-{phase}-{identifier}-{label}-{rank}.json"', 'f"family-{phase}-{identifier}-{label}-{rank}{record_position()}.json"'),
        ("            if len(x) != expected_rows or not 0 <= row < len(x):",
         "            if not forward_size(len(x), expected_rows) or not 0 <= row < len(x):"),
        ("            if desc != site[\"descriptor\"] or digest(layer.weight) != site[\"weight\"]:",
         "            if desc != site[\"descriptor\"] or (not clean() and digest(layer.weight) != site[\"weight\"]):"),
        ("            result = stock()\n            start = torch.cuda.Event", """            if clean():
                if len(x) == 1:
                    return project(x, layer.weight)
                result = stock()
                result[row].copy_(project(x[row:row+1], layer.weight)[0])
                return result
            result = stock()
            start = torch.cuda.Event"""),
    ))
    patch(root / "shared_gate_family.py", (
        ("from focal_gdn import coordinate", "from focal_gdn import coordinate\nfrom expanded_window import clean, forward_size, record_position"),
        ('f"ie022-{phase}-{site}-{arm}-{rank}.json"', 'f"ie022-{phase}-{site}-{arm}-{rank}{record_position()}.json"'),
        ('        if not supported or record["descriptor"] != descriptor or record["weight"] != digest(layer.weight):',
         '        if not supported or record["descriptor"] != descriptor or (not clean() and record["weight"] != digest(layer.weight)):'),
        ('        output, bias = layer(x)\n        start, end',
         '''        if not forward_size(len(x), 1 if arm.startswith("solo") else 1418):
            raise ValueError("packed shared projection exceeded the guarded geometry")
        if clean():
            if len(x) == 1:
                return project_shared_gate(x, layer.weight), None
            output, bias = layer(x)
            output[row].copy_(project_shared_gate(x[row:row+1], layer.weight)[0])
            return output, bias
        output, bias = layer(x)
        start, end'''),
    ))


if __name__ == "__main__":
    install(Path(sys.argv[1]))
