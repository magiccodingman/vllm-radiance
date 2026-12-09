"""Install against a verified unmodified frozen replay hook."""
from pathlib import Path
import sys


def replace(path, old, new):
    source = path.read_text()
    if source.count(old) != 1:
        raise ValueError(f"ambiguous candidate anchor in {path}")
    source = source.replace(old, new)
    compile(source, str(path), "exec")
    path.write_text(source)


root = Path(sys.argv[1])
replace(root / "replay_gemm.py",
        '    with (ROOT / f"{label}-replay-rank{rank}.json").open("x") as stream:',
        '''    if not observed["native_match"] or observed["differing_elements"] != (2 if expected_rows == 1418 else 0):
        raise ValueError("stock projection delta did not reproduce")
    from down_candidate import compare_candidate

    observed["candidate"] = compare_candidate(matrix, row, normalized, weight, low, linear, compare)
    with (ROOT / f"{label}-replay-rank{rank}.json").open("x") as stream:''')
replace(root / "model.py",
        '        try:\n            hidden_states, block_input, injection = mlp_hc.combine_and_mix(',
        '''        if self.layer_idx == 3:
            mlp_hc.radiance_layer3_candidate = True
        try:
            hidden_states, block_input, injection = mlp_hc.combine_and_mix(''')
replace(root / "hyperconnection.py",
        '               xn, lowrank, hc_combine_norm)',
        '''               xn, lowrank, hc_combine_norm)
        if getattr(self, "radiance_layer3_candidate", False):
            from down_candidate import layer3_override

            lowrank = layer3_override(self, xn, lowrank)''')
