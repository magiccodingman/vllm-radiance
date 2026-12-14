"""Stage an observation-only target decoder overlay for the pinned IE-026 image."""
import argparse
import hashlib
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--sweep", action="store_true")
parser.add_argument("--sweep-limit", type=int, default=40)
parser.add_argument("--sweep-sample-tail", action="store_true")
parser.add_argument("--sweep-layer-ten", action="store_true")
parser.add_argument("--layer-two", action="store_true")
parser.add_argument("--qsa-three", action="store_true")
parser.add_argument("--gdn-four", action="store_true")
parser.add_argument("--gdn-thirteen", action="store_true")
parser.add_argument("--post-gdn-thirteen", action="store_true")
parser.add_argument("--post-norm-family-tail", action="store_true")
parser.add_argument("--post-norm-boundary", action="store_true")
parser.add_argument("--layer-eighteen-gdn", action="store_true")
parser.add_argument("--post-layer-eighteen-tail", action="store_true")
parser.add_argument("--trace-layer-20-23-exits", action="store_true")
parser.add_argument("--layer-twenty-boundary", action="store_true")
parser.add_argument("--post-layer-twenty-tail", action="store_true")
parser.add_argument("--layer-twenty-one-boundary", action="store_true")
parser.add_argument("--post-layer-twenty-one-tail", action="store_true")
parser.add_argument("--layer-twenty-two-boundary", action="store_true")
parser.add_argument("--layer-twenty-two-hc", action="store_true")
parser.add_argument("--layer-twenty-three-boundary", action="store_true")
parser.add_argument("--layer-twenty-three-qsa", action="store_true")
parser.add_argument("--layer-twenty-four-boundary", action="store_true")
parser.add_argument("--post-layer-twenty-four-tail", action="store_true")
parser.add_argument("--layer-twenty-five-boundary", action="store_true")
parser.add_argument("--layer-twenty-six-boundary", action="store_true")
args = parser.parse_args()
if args.layer_twenty_six_boundary and not args.layer_twenty_five_boundary:
    parser.error("--layer-twenty-six-boundary requires --layer-twenty-five-boundary")
if args.layer_twenty_five_boundary and not args.post_layer_twenty_four_tail:
    parser.error("--layer-twenty-five-boundary requires --post-layer-twenty-four-tail")
if args.post_layer_twenty_four_tail and not args.layer_twenty_four_boundary:
    parser.error("--post-layer-twenty-four-tail requires --layer-twenty-four-boundary")
if args.layer_twenty_four_boundary and not args.layer_twenty_three_qsa:
    parser.error("--layer-twenty-four-boundary requires --layer-twenty-three-qsa")
if args.layer_twenty_three_qsa and not args.layer_twenty_three_boundary:
    parser.error("--layer-twenty-three-qsa requires --layer-twenty-three-boundary")
if args.layer_twenty_three_boundary and not args.layer_twenty_two_boundary:
    parser.error("--layer-twenty-three-boundary requires --layer-twenty-two-boundary")
if args.layer_twenty_two_hc and not args.layer_twenty_two_boundary:
    parser.error("--layer-twenty-two-hc requires --layer-twenty-two-boundary")
if args.layer_twenty_two_boundary and not args.post_layer_twenty_one_tail:
    parser.error("--layer-twenty-two-boundary requires --post-layer-twenty-one-tail")
if args.post_layer_twenty_one_tail and not args.layer_twenty_one_boundary:
    parser.error("--post-layer-twenty-one-tail requires --layer-twenty-one-boundary")
if args.layer_twenty_one_boundary and not args.post_layer_twenty_tail:
    parser.error("--layer-twenty-one-boundary requires --post-layer-twenty-tail")
if args.post_layer_twenty_tail and not args.layer_twenty_boundary:
    parser.error("--post-layer-twenty-tail requires --layer-twenty-boundary")
if args.layer_twenty_boundary and not args.post_layer_eighteen_tail:
    parser.error("--layer-twenty-boundary requires --post-layer-eighteen-tail")
if args.trace_layer_20_23_exits and not args.post_layer_eighteen_tail:
    parser.error("--trace-layer-20-23-exits requires --post-layer-eighteen-tail")
if args.post_layer_eighteen_tail and not args.layer_eighteen_gdn:
    parser.error("--post-layer-eighteen-tail requires --layer-eighteen-gdn")
if args.layer_eighteen_gdn and not args.post_norm_boundary:
    parser.error("--layer-eighteen-gdn requires --post-norm-boundary")
source, output = args.source, args.output
sweep, layer_two, qsa_three = args.sweep, args.layer_two, args.qsa_three
if qsa_three and not layer_two:
    parser.error("--qsa-three requires the layer-two carry trace")
if not 1 <= args.sweep_limit <= 40 or ((args.sweep_limit != 40 or args.sweep_sample_tail) and not sweep):
    parser.error("--sweep-limit requires an enabled sweep with at most 40 layers")
if args.sweep_layer_ten and not args.sweep_sample_tail:
    parser.error("--sweep-layer-ten requires --sweep-sample-tail")
if args.post_norm_boundary and not (
    args.sweep_sample_tail and args.sweep_limit == 4 and args.gdn_thirteen
):
    parser.error("--post-norm-boundary requires the layer-13 trace and a sampled four-layer sweep")
raw = source.read_bytes()
if hashlib.sha256(raw).hexdigest() != "2264a838a1de886f85e9887398d032814a3ee140dc3d9c9faae00dc3f47a8a02":
    raise SystemExit("unexpected Qwen4 decoder source")
code = raw.decode()
start = code.index("class Qwen4ExpDecoderLayer(")
end = code.index("class Qwen4ExpMixtureOfExperts(", start)
layer = code[start:end]
edits = {
    '        attn_hc = self.attn_hyper_connection\n': '''        from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

        if observe_first_layer:
            observe_target_layer("input", hidden_states)
        attn_hc = self.attn_hyper_connection
''',
    '        aux_taps: list[torch.Tensor] | None = None,\n':
        '        aux_taps: list[torch.Tensor] | None = None,\n        observe_first_layer: bool = False,\n',
    '        # Fuse a pending combine': '''        if observe_first_layer:
            observe_target_layer("after_ple", hidden_states)
        # Fuse a pending combine''',
    '        if aux_taps is not None:\n': '''        if observe_first_layer:
            observe_target_layer("attention_input", block_input)
            observe_target_layer("attention_injection", injection)
        if aux_taps is not None:
''',
    '        mlp_hc = self.mlp_hyper_connection\n': '''        if observe_first_layer:
            observe_target_layer("attention_result", attn_out)
        mlp_hc = self.mlp_hyper_connection
''',
    '        if self.use_sequence_parallel:\n            # MoE': '''        if observe_first_layer:
            observe_target_layer("mlp_input", block_input)
            observe_target_layer("mlp_injection", injection)
            observe_target_layer("mlp_residual", hidden_states)
        if self.use_sequence_parallel:
            # MoE''',
    '        return hidden_states, mlp_out, injection\n': '''        if observe_first_layer:
            observe_target_layer("mlp_result", mlp_out)
        return hidden_states, mlp_out, injection
''',
}
for old, new in edits.items():
    if layer.count(old) != 1:
        raise SystemExit(f"decoder trace anchor mismatch: {old!r}")
    layer = layer.replace(old, new)
code = code[:start] + layer + code[end:]
anchor = '                aux_taps=aux_taps if layer_idx in self.aux_hidden_state_layers else None,\n'
if code.count(anchor) != 1:
    raise SystemExit("decoder loop anchor mismatch")
focus = 2 if layer_two else 0
code = code.replace(anchor, anchor + f"                observe_first_layer=layer_idx == {focus},\n")
if sweep:
    anchor = "            if deepstack_input_embeds is not None and layer_idx < len(\n"
    if code.count(anchor) != 1:
        raise SystemExit("decoder exit anchor mismatch")
    tail_layers = (8, 9, 10, 11) if args.sweep_layer_ten else (8, 9, 11, 19, 27, 39)
    if args.gdn_thirteen:
        tail_layers += (12, 13)
    if args.post_gdn_thirteen:
        tail_layers += (14, 15, 16)
    if args.post_norm_family_tail:
        tail_layers = (13, 16, 17, 19, 23)
    if args.post_norm_boundary:
        tail_layers = (13, 16, 17, 18, 19)
    if args.post_layer_eighteen_tail:
        tail_layers = (13, 19, 24, 31, 39)
    if args.trace_layer_20_23_exits:
        tail_layers = (13, 20, 21, 22, 23)
    if args.layer_twenty_boundary:
        tail_layers = (13, 19, 20)
    if args.post_layer_twenty_tail:
        tail_layers = (13, 21, 24)
    if args.layer_twenty_one_boundary:
        tail_layers = (13, 21)
    if args.post_layer_twenty_one_tail:
        tail_layers = (13, 22, 24)
    if args.layer_twenty_two_hc:
        tail_layers = (13, 22)
    if args.layer_twenty_three_boundary:
        tail_layers = (13, 23, 24)
    if args.layer_twenty_three_qsa:
        tail_layers = (13, 23)
    if args.layer_twenty_four_boundary:
        tail_layers = (13, 24)
    if args.post_layer_twenty_four_tail:
        tail_layers = (13, 25, 28)
    if args.layer_twenty_five_boundary:
        tail_layers = (13, 25)
    if args.layer_twenty_six_boundary:
        tail_layers = (13, 26, 28)
    tail_filter = f" or layer_idx in {tail_layers}" if args.sweep_sample_tail else ""
    code = code.replace(anchor, f"""            if layer_idx < {args.sweep_limit}{tail_filter}:
                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

                for name, tensor in (
                    ("residual", hidden_states), ("block", block_output), ("injection", injection)
                ):
                    observe_target_layer(f"exit.{{layer_idx:02d}}.{{name}}", tensor)
""" + anchor)
if layer_two:
    anchor = '        attn_hc = self.attn_hyper_connection\n'
    replacement = """            observe_target_layer("prior_block", prev_block_output)
            observe_target_layer("prior_injection", prev_injection)
        attn_hc = self.attn_hyper_connection
"""
    if code.count(anchor) != 1:
        raise SystemExit("decoder prior-state anchor mismatch")
    code = code.replace(anchor, replacement)
    anchor = '        # Fuse a pending combine'
    replacement = """            if prev_block_output is not None and prev_injection is not None:
                observe_target_layer("pre_mix_block", prev_block_output)
                observe_target_layer("pre_mix_injection", prev_injection)
        # Fuse a pending combine"""
    if code.count(anchor) != 1:
        raise SystemExit("decoder pre-mix anchor mismatch")
    code = code.replace(anchor, replacement)
    anchor = '        if self.use_hc_sequence_parallel:\n            # Positions retain'
    replacement = """        if observe_first_layer:
            observe_target_layer("attention_residual", hidden_states)
        if self.use_hc_sequence_parallel:
            # Positions retain"""
    if code.count(anchor) != 1:
        raise SystemExit("decoder attention-mix anchor mismatch")
    code = code.replace(anchor, replacement)
if qsa_three or args.gdn_four or args.gdn_thirteen or args.post_norm_boundary:
    for needle, insert in (
        ("        attn_hc = self.attn_hyper_connection\n", '            observe_target_layer("layer3.input", hidden_states)\n'),
        ("        if aux_taps is not None:\n", '            observe_target_layer("layer3.attention_input", block_input)\n'),
        ("        mlp_hc = self.mlp_hyper_connection\n", '            observe_target_layer("layer3.attention_result", attn_out)\n'),
        ("        if self.use_sequence_parallel:\n            # MoE", '            observe_target_layer("layer3.mlp_input", block_input)\n'),
        ("        return hidden_states, mlp_out, injection\n", '            observe_target_layer("layer3.mlp_result", mlp_out)\n'),
    ):
        if code.count(needle) != 1:
            raise SystemExit(f"layer three decoder trace anchor mismatch: {needle!r}")
        trace = ""
        if qsa_three:
            trace += "        if self.layer_idx == 3:\n" + insert
        if args.gdn_four:
            trace += "        if self.layer_idx == 4:\n" + insert.replace("layer3.", "layer4.")
        if args.gdn_thirteen:
            trace += "        if self.layer_idx == 13:\n" + insert.replace("layer3.", "layer13.")
        if args.post_norm_boundary and needle in (
            "        mlp_hc = self.mlp_hyper_connection\n",
            "        if self.use_sequence_parallel:\n            # MoE",
        ):
            trace += (
                "        if self.layer_idx in (18, 19):\n"
                + insert.replace('"layer3.', 'f"layer{self.layer_idx}.')
            )
        if args.layer_eighteen_gdn and needle == "        if aux_taps is not None:\n":
            trace += "        if self.layer_idx == 18:\n" + insert.replace("layer3.", "layer18.")
        if args.layer_twenty_boundary and not args.layer_twenty_six_boundary:
            if needle == "        if aux_taps is not None:\n":
                trace += """        if self.layer_idx == 20:
            observe_target_layer("layer20.attention_residual", hidden_states)
            observe_target_layer("layer20.attention_input", block_input)
            observe_target_layer("layer20.attention_injection", injection)
"""
            if needle == "        mlp_hc = self.mlp_hyper_connection\n":
                trace += '        if self.layer_idx == 20:\n            observe_target_layer("layer20.attention_result", attn_out)\n'
            if needle == "        if self.use_sequence_parallel:\n            # MoE":
                trace += '        if self.layer_idx == 20:\n            observe_target_layer("layer20.mlp_input", block_input)\n'
        if args.layer_twenty_one_boundary and needle in (
            "        if aux_taps is not None:\n",
            "        mlp_hc = self.mlp_hyper_connection\n",
            "        if self.use_sequence_parallel:\n            # MoE",
        ):
            layer = 23 if args.layer_twenty_three_boundary else 22 if args.layer_twenty_two_boundary else 21
            if args.layer_twenty_four_boundary:
                layer = 24
            if args.layer_twenty_five_boundary:
                layer = 25
            if args.layer_twenty_six_boundary:
                layer = 26
            trace += f"        if self.layer_idx == {layer}:\n" + insert.replace("layer3.", f"layer{layer}.")
        code = code.replace(needle, trace + needle)
compile(code, str(output), "exec")
with output.open("x") as stream:
    stream.write(code)
