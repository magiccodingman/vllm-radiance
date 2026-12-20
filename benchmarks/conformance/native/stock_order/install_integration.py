"""Install the opt-in research observer against the pinned runtime."""
from pathlib import Path
import sys


def replace(path, old, new, scoped=False):
    source = path.read_text()
    if scoped:
        anchor = "    def combine_and_mix("
        head, source = source.split(anchor, 1)
        head += anchor
    else:
        head = ""
    if source.count(old) != 1:
        raise ValueError(f"unexpected integration anchor in {path}")
    source = head + source.replace(old, new, 1)
    compile(source, str(path), "exec")
    path.write_text(source)


root, driver = map(Path, sys.argv[1:])
anchor = "            lowrank, injection, _ = down_and_injection.split(split_sizes, dim=-1)"
replace(root / "hyperconnection.py", anchor, anchor + '''
            if _radiance_getenv("RADIANCE_IE017_HC_STOCK_ORDER") == "1":
                from experimental_hc import substitute
                lowrank = substitute(self, xn, lowrank)''', scoped=True)
replace(root / "model.py",
        "def _phase2_width_layer_capture(layer, stage, value, positions, input_ids):",
        '''def _phase2_width_layer_capture(layer, stage, value, positions, input_ids):
    from os import getenv
    if getenv("RADIANCE_IE017_HC_STOCK_ORDER") == "1":
        from experimental_hc import trace
        trace(layer.layer_idx, stage, value, positions)''')
replace(driver, '    solo = label.startswith("solo-")',
        '''    ie017_trace = dest / "captures/ie017-trace"
    if label.endswith("-trace"):
        ie017_trace.write_text(f"{label} ie004-{keys[1]}\\n")
    solo = label.startswith("solo-")''')
replace(driver, '        plan_path.unlink(missing_ok=True)',
        '        plan_path.unlink(missing_ok=True)\n        ie017_trace.unlink(missing_ok=True)')
