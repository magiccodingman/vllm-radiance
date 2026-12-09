"""Install isolated shared family and independent routed capture sites."""
from pathlib import Path
import sys

from install_layer5 import replace


def install(root):
    model = root / "qwen3_moe.py"
    left, body = model.read_text().split("class Qwen3MoeMLP(", 1)
    body = replace(body, "        gate_up, _ = self.gate_up_proj(x)\n", '''        if ".mlp.shared_expert.gate_up_proj" in self.gate_up_proj.prefix:
            from shared_gate_family import observe
            gate_up, _ = observe(self.gate_up_proj, x)
        else:
            gate_up, _ = self.gate_up_proj(x)
''')
    source = left + "class Qwen3MoeMLP(" + body
    compile(source, str(model), "exec")
    model.write_text(source)

    runner = root / "moe_runner.py"
    source = runner.read_text()
    source = replace(source, "        if shared_experts_overlapping:\n            assert self._shared_experts is not None",
                     '''        if self.layer_id == 7:
            from moe_site_trace import routed
            routed(self, hidden_states, locals().get("topk_ids"), locals().get("topk_weights"), fused_out)
        if shared_experts_overlapping:
            assert self._shared_experts is not None''')
    source = replace(source, "            return self._maybe_combine(\n                shared_output,\n                hidden_states,",
                     '''            if self.layer_id == 7:
                from moe_site_trace import routed_combination
                routed_combination(self, shared_output, hidden_states)
            return self._maybe_combine(
                shared_output,
                hidden_states,''')
    compile(source, str(runner), "exec")
    runner.write_text(source)


if __name__ == "__main__":
    install(Path(sys.argv[1]))
