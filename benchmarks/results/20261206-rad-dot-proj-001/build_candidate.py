"""Apply a uniquely anchored research-only indexer overlay."""
from pathlib import Path
import sys


p = Path(sys.argv[1])
source = p.read_text()
anchor = "        qk, _ = self.index_qk_proj(hidden_states)\n"
if source.count(anchor) != 1:
    raise ValueError("expected exactly one retained indexer projection")
replacement = '''        import os

        if os.environ.get("RADIANCE_RAD_DOT_PROJ_001") == "1":
            from rad_dot_projection_policy import project

            qk, _ = project(self, hidden_states, enabled=True)
        else:
            qk, _ = self.index_qk_proj(hidden_states)
'''
source = source.replace(anchor, replacement, 1)
compile(source, str(p), "exec")
p.write_text(source)
