"""Trace the layer-four MLP HyperConnection on the pinned verifier image."""
import hashlib
import sys
from pathlib import Path

source, output = map(Path, sys.argv[1:3])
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
