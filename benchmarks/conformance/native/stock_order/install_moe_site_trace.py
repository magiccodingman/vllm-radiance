"""Instrument copied shared packed projection and pre-combination routed output."""
from pathlib import Path
import sys

from install_layer5 import replace


def change(path, scoped_class, old, new):
    text = path.read_text()
    head, scoped = text.split(scoped_class, 1)
    result = head + scoped_class + replace(scoped, old, new)
    compile(result, str(path), "exec")
    path.write_text(result)


def install(directory):
    change(directory / "qwen3_moe.py", "class Qwen3MoeMLP(",
           "        gate_up, _ = self.gate_up_proj(x)\n",
           '''        if ".layers.7.mlp.shared_expert.gate_up_proj" in self.gate_up_proj.prefix:
            from moe_site_trace import shared_linear
            gate_up, _ = shared_linear(self.gate_up_proj, x)
        else:
            gate_up, _ = self.gate_up_proj(x)
''')
    change(directory / "moe_runner.py", "class MoERunner(",
           "        if shared_experts_overlapping:\n            assert self._shared_experts is not None",
           '''            if ".layers.7.mlp." in self.layer_name:
                from moe_site_trace import routed
                routed(self, hidden_states, topk_ids, topk_weights, fused_out)

        if shared_experts_overlapping:
            assert self._shared_experts is not None''')


if __name__ == "__main__":
    install(Path(sys.argv[1]))
