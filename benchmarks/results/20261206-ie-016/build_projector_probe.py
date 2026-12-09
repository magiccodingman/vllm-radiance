"""Appends the query producer evidence to a retained selector probe."""
from pathlib import Path
import sys

from build_selector_probe import apply


if __name__ == "__main__":
    root = Path(sys.argv[1])
    anchor = "        qk, _ = self.index_qk_proj(hidden_states)\n"
    apply(root / "qsa-indexer.py", [(anchor, anchor + '''
        if self.layer_id == 35:
            from ie016_selector_probe import capture
            from ie016_projector_probe import capture_projection
            context = capture()
            if context is not None:
                capture_projection(context, self, hidden_states, qk)
''')])
    anchor = "            drain(state[1], ROOT / f'{state[0]}-selector-rank-{rank}.pt')\n"
    apply(root / "ie015_probe.py", [(anchor, anchor + '''
            from ie016_projector_probe import drain_projection
            drain_projection(state[1], ROOT / f'{state[0]}-projector-rank-{rank}.json')
''')])
