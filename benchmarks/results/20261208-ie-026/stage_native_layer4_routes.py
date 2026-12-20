"""Stage passive AITER route custody on exact private diagnostic source copies."""
import argparse
from hashlib import sha256
from pathlib import Path


def replace_exact(path, original, needle, replacement):
    data = path.read_bytes()
    if sha256(data).hexdigest() != original or data.decode().count(needle) != 1:
        raise ValueError(f"unexpected sealed route hook source {path.name}")
    updated = data.decode().replace(needle, replacement)
    compile(updated, str(path), "exec")
    return updated


def stage(model, experts, *, layer=4):
    if layer not in (2, 4):
        raise ValueError("unsupported native route observer layer")
    module = f"native_layer{layer}_routes"
    site = """            final_hidden_states = self.experts(
                hidden_states=hidden_states, router_logits=hidden_states
            )"""
    result = replace_exact(model, "a487991c5be92321b58e8296f5a9089afede62d01564de87ef923dc3d8f7c1a3",
                           site, f"            from {module} import route_scope\n"
                           "            with route_scope(moe_history_layer, moe_history_positions):\n"
                           + "\n".join("    " + line for line in site.splitlines()))
    seam = "    gammas = routing_data.gate_scal if routing_data else None\n"
    observe = replace_exact(experts, "54776ce9847ff5db434e4c51f3ca61f90f81de2d399961dcb8c9e85f1db739bc",
                            seam, seam + f"""    from {module} import observe_native_route
    observe_native_route(gating_output, routing_data, gather_idx, scatter_idx, topk=topk,
                         renormalize=renormalize, expert_map=expert_map, score_mode=score_mode,
                         hash_table=hash_indices_table, on_input=apply_router_weight_on_input,
                         scale=scale, group_count=num_expert_group, topk_group=topk_group)
""")
    model.write_text(result)
    experts.write_text(observe)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="private copy of archived qwen3_next.py")
    parser.add_argument("experts", type=Path, help="private copy of installed aiter_mxfp4_w4a16_moe.py")
    parser.add_argument("--layer", type=int, choices=(2,4), default=4)
    args = parser.parse_args()
    stage(args.model, args.experts, layer=args.layer)
