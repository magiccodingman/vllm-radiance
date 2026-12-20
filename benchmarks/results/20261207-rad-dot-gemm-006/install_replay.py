"""Mount the bounded replay behind the existing passive owner gate."""
from pathlib import Path
import sys

path = Path(sys.argv[1])
source = path.read_text()
head, tail = source.split("    def combine_and_mix(", 1)
anchor = "        hidden_states, xn = hc_combine_norm("
if tail.count(anchor) != 1:
    raise ValueError("unexpected combine source")
tail = tail.replace(anchor, "        replay_residual = hidden_states\n" + anchor, 1)
anchor = '        _hc_observe("down", lowrank)'
if tail.count(anchor) != 1:
    raise ValueError("unexpected projection source")
tail = tail.replace(anchor, anchor + """
        from replay_gemm import replay

        replay(self, replay_residual, prev_block_output, prev_injection,
               xn, lowrank, hc_combine_norm)""", 1)
source = head + "    def combine_and_mix(" + tail
compile(source, str(path), "exec")
path.write_text(source)
