"""Trace the layer-four MLP HyperConnection on the pinned verifier image."""
import hashlib
import sys
from pathlib import Path

def stage_layer8(raw):
    if hashlib.sha256(raw).hexdigest() != "b4787c9a8450ab7de000f990b4aa46dd9f59b6c8f391e7b01a5ce7a50eacc2ea":
        raise ValueError("unexpected layer-8 attention HyperConnection source")
    text = raw.decode()
    start = text.index("    def combine_and_mix(")
    end = text.index("    def combine(", start)
    body = text[start:end]
    trigger = '        trace_hc1 = self.input_mix_weight_up.prefix.endswith(\n'
    setup = """        trace_hc8 = self.input_mix_weight_up.prefix.endswith(
            ".layers.8.attn_hyper_connection.input_mix_weight_up"
        )
        if trace_hc8:
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            observe_target_layer("attn_hc8.residual_in", hidden_states)
            observe_target_layer("attn_hc8.block_in", prev_block_output)
            observe_target_layer("attn_hc8.injection_in", prev_injection)
"""
    anchors = {
        '            observe_target_layer("hc1.norm", xn)\n': (
            ("residual_out", "hidden_states"), ("norm", "xn"),
        ),
        '            observe_target_layer("hc1.down", lowrank)\n': (("down", "lowrank"),),
        '        lowrank = hc_silu(lowrank, self.hc_count)\n': (("silu", "lowrank"),),
        '            observe_target_layer("hc1.up", gate)\n': (("up", "gate"),),
        '        gate = replay_projection_family(hc_prefix, "up", lowrank, gate)\n': (("effective_up", "gate"),),
        '        block_input = hc_gate_mix(xn, gate, self.hc_count)\n': (("mixed", "block_input"),),
    }
    if body.count(trigger) != 1:
        raise ValueError("unexpected layer-8 attention HyperConnection trace anchor")
    body = body.replace(trigger, setup + trigger)
    for old, taps in anchors.items():
        if body.count(old) != 1:
            raise ValueError(f"unexpected layer-8 attention HyperConnection anchor: {old!r}")
        hook = "        if trace_hc8:\n" + "".join(
            f'            observe_target_layer("attn_hc8.{site}", {tensor})\n' for site, tensor in taps
        )
        body = body.replace(old, old + hook)
    return text[:start] + body + text[end:]


def stage_layer8_packed(raw, *, replay=False):
    if hashlib.sha256(raw).hexdigest() != "a84e0e4527d407e186bcb0f687b86ff3ca3b41df601ea0c079ecdcba43fbedf4":
        raise ValueError("unexpected traced layer-8 HyperConnection source")
    text = raw.decode()
    start = text.index("    def combine_and_mix(")
    end = text.index("    def combine(", start)
    body = text[start:end]
    anchor = "            down_and_injection = self.input_mix_weight_down_block_inject(xn)\n"
    if body.count(anchor) != 1:
        raise ValueError("unexpected packed HyperConnection trace anchor")
    hook = """            if trace_hc8:
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_hc8_packed_down

                capture_hc8_packed_down(xn, self.input_mix_weight_down_block_inject.weight, down_and_injection)
"""
    split = "            lowrank, injection, _ = down_and_injection.split(split_sizes, dim=-1)\n"
    if body.count(split) != 1:
        raise ValueError("unexpected HyperConnection injection split")
    body = body.replace(anchor, anchor + hook).replace(
        split, split + '            if trace_hc8:\n                observe_target_layer("attn_hc8.injection_out", injection)\n',
    )
    if replay:
        anchor = '        lowrank = hc_silu(lowrank, self.hc_count)\n'
        if body.count(anchor) != 1:
            raise ValueError("unexpected layer-8 replay anchor")
        body = body.replace(anchor, """        if trace_hc8:
            from vllm.v1.worker.gpu.radiance_grouped_observer import replay_hc8_down_reference

            lowrank = replay_hc8_down_reference(xn, lowrank)
            observe_target_layer("attn_hc8.down_replayed", lowrank)
""" + anchor)
    return text[:start] + body + text[end:]


source, output = map(Path, sys.argv[1:3])
if sys.argv[3:] in (["--layer8-packed"], ["--layer8-replay"]):
    staged = stage_layer8_packed(source.read_bytes(), replay=sys.argv[3] == "--layer8-replay")
    compile(staged, str(output), "exec")
    with output.open("x") as stream:
        stream.write(staged)
    raise SystemExit(0)

if sys.argv[3:] == ["--layer8-attention"]:
    staged = stage_layer8(source.read_bytes())
    compile(staged, str(output), "exec")
    with output.open("x") as stream:
        stream.write(staged)
    raise SystemExit(0)

down_replay = sys.argv[3:] == ["--down-replay"]
if sys.argv[3:] and not down_replay:
    raise SystemExit("expected --down-replay")
raw = source.read_bytes()
if hashlib.sha256(raw).hexdigest() != "b953cdf0288cadef1ae96cce14f22c66bfa6a97e796c61d34f1479d70be02a70":
    raise SystemExit("unexpected HyperConnection source")
text = raw.decode()
start = text.index("    def combine_and_mix(")
end = text.index("    def combine(", start)
body = text[start:end]
edits = {
    "        if (\n            self.hc_two_stage_max_tokens\n": """        trace = self.input_mix_weight_up.prefix.endswith(
            ".layers.4.mlp_hyper_connection.input_mix_weight_up"
        )
        if trace:
            from vllm.v1.worker.gpu.radiance_grouped_observer import (
                observe_target_layer, substitute_target_projection,
            )

            observe_target_layer("hc4.residual_in", hidden_states)
            observe_target_layer("hc4.block_in", prev_block_output)
            observe_target_layer("hc4.injection_in", prev_injection)
        if (
            self.hc_two_stage_max_tokens
""",
    "        if self.use_combine:\n": """        if trace:
            observe_target_layer("hc4.residual_out", hidden_states)
            observe_target_layer("hc4.norm", xn)
        if self.use_combine:
""",
    "        lowrank = hc_silu(lowrank, self.hc_count)\n": """        if trace:
            observe_target_layer("hc4.down", lowrank)
            observe_target_layer("hc4.injection_out", injection)
        lowrank = hc_silu(lowrank, self.hc_count)
        if trace:
            observe_target_layer("hc4.silu", lowrank)
""",
    "        block_input = hc_gate_mix(xn, gate, self.hc_count)\n": """        if trace:
            import torch.distributed as dist

            observe_target_layer("hc4.up_stock", gate)
            gate = substitute_target_projection(
                lowrank, gate, site="hc4.up", rank=dist.get_rank(), marker="target-hc-four",
            )
            observe_target_layer("hc4.up_replayed", gate)
        block_input = hc_gate_mix(xn, gate, self.hc_count)
        if trace:
            observe_target_layer("hc4.mixed", block_input)
""",
}
for old, new in edits.items():
    if down_replay and old == "        lowrank = hc_silu(lowrank, self.hc_count)\n":
        anchor = '            observe_target_layer("hc4.injection_out", injection)\n'
        new = new.replace(anchor, anchor + """            import torch.distributed as dist

            lowrank = substitute_target_projection(
                xn, lowrank, site="hc4.down", rank=dist.get_rank(), marker="target-hc-four-down",
            )
            observe_target_layer("hc4.down_replayed", lowrank)
""")
    if body.count(old) != 1:
        raise SystemExit(f"unexpected HyperConnection anchor: {old!r}")
    body = body.replace(old, new)
text = text[:start] + body + text[end:]
compile(text, str(output), "exec")
with output.open("x") as stream:
    stream.write(text)
