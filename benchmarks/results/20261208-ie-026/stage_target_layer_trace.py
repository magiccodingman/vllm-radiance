"""Stage an observation-only target decoder overlay for the pinned IE-026 image."""
import hashlib
import sys
from pathlib import Path

source, output = map(Path, sys.argv[1:3])
flags = sys.argv[3:]
if len(flags) != len(set(flags)) or set(flags) - {"--sweep", "--layer-two", "--qsa-three"}:
    raise SystemExit("unexpected target decoder trace mode")
sweep = "--sweep" in flags
layer_two = "--layer-two" in flags
qsa_three = "--qsa-three" in flags
if qsa_three and not layer_two:
    raise SystemExit("--qsa-three requires the layer-two carry trace")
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
    code = code.replace(anchor, """            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            for name, tensor in (
                ("residual", hidden_states), ("block", block_output), ("injection", injection)
            ):
                observe_target_layer(f"exit.{layer_idx:02d}.{name}", tensor)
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
if qsa_three:
    for needle, insert in (
        ("        attn_hc = self.attn_hyper_connection\n", '            observe_target_layer("layer3.input", hidden_states)\n'),
        ("        if aux_taps is not None:\n", '            observe_target_layer("layer3.attention_input", block_input)\n'),
        ("        mlp_hc = self.mlp_hyper_connection\n", '            observe_target_layer("layer3.attention_result", attn_out)\n'),
        ("        if self.use_sequence_parallel:\n            # MoE", '            observe_target_layer("layer3.mlp_input", block_input)\n'),
        ("        return hidden_states, mlp_out, injection\n", '            observe_target_layer("layer3.mlp_result", mlp_out)\n'),
    ):
        if code.count(needle) != 1:
            raise SystemExit(f"layer three decoder trace anchor mismatch: {needle!r}")
        code = code.replace(needle, "        if self.layer_idx == 3:\n" + insert + needle)
compile(code, str(output), "exec")
with output.open("x") as stream:
    stream.write(code)
