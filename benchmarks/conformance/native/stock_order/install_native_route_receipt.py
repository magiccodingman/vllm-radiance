"""Observe the real AITER top-k, sort map and pre-combine result."""
from pathlib import Path
import sys

from install_layer5 import replace


def install(root):
    path = root / "moe_runner.py"
    source = path.read_text()
    old = '''            fused_out = self.routed_experts.forward_monolithic(
                x=hidden_states,
                router_logits=router_logits,
                input_ids=input_ids,
                x_scale=hidden_states_scale,
            )'''
    new = '''            from native_route_receipt import route_scope
            with route_scope(self.layer_id):
'''+ "\n".join("    " + line for line in old.splitlines())
    source = replace(source, old, new)
    compile(source, str(path), "exec")
    path.write_text(source)
    path = root / "aiter_mxfp4_w4a16_moe.py"
    source = path.read_text()
    left, rest = source.split("def aiter_triton_kernel_w4a16_moe_forward(", 1)
    rest, right = rest.split("\n\nclass AiterW4A16ExpertsMonolithic", 1)
    rest = replace(rest, "    return out\n", '''    from native_route_receipt import observe
    observe(routing_data, gather_idx, scatter_idx, hidden_states, out, w1_data, w2_data,
            w1_wscale, w2_wscale, intermediate, swz, apply_router_weight_on_input)
    return out
''')
    source = left + "def aiter_triton_kernel_w4a16_moe_forward(" + rest + "\n\nclass AiterW4A16ExpertsMonolithic" + right
    compile(source, str(path), "exec")
    path.write_text(source)


if __name__ == "__main__":
    install(Path(sys.argv[1]))
