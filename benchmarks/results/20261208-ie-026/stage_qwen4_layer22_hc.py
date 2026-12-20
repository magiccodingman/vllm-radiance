"""Capture layer-22 attention HyperConnection stages in the pinned verifier."""
import argparse
import hashlib
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--layer", type=int, choices=(1, 22, 39), default=22)
parser.add_argument("--attention", action="store_true")
args = parser.parse_args()
if args.attention and args.layer != 1:
    parser.error("the additional attention tap is pinned to layer 1")
source, output = args.source, args.output
raw = source.read_bytes()
expected = ("1af606cd0d0c34fd996dc9c90f803f125e926aa99e8d00672f444821ccec7283"
            if args.layer == 1 else
            "31c129a2c8ebf6a717aff669e99f4a966e5c7d732fa10a2e1cf789f8ef9039f4")
if args.attention:
    expected = "b4787c9a8450ab7de000f990b4aa46dd9f59b6c8f391e7b01a5ce7a50eacc2ea"
if hashlib.sha256(raw).hexdigest() != expected:
    raise SystemExit("unexpected HyperConnection replay source")
code = raw.decode()
start = code.index("    def combine_and_mix(")
end = code.index("    def combine(", start)
body = code[start:end]
for anchor, inserted in (
    ("        if trace:\n", """        trace_hc22 = self.input_mix_weight_up.prefix.endswith(
            ".layers.22.attn_hyper_connection.input_mix_weight_up"
        )
        if trace_hc22:
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            observe_target_layer("hc22.residual_in", hidden_states)
            observe_target_layer("hc22.block_in", prev_block_output)
            observe_target_layer("hc22.injection_in", prev_injection)
"""),
    ("        if self.use_combine:\n", """        if trace_hc22:
            observe_target_layer("hc22.residual_out", hidden_states)
            observe_target_layer("hc22.norm", xn)
"""),
    ('        lowrank = replay_projection_family(hc_prefix, "down", xn, lowrank)\n', """        if trace_hc22:
            observe_target_layer("hc22.down", lowrank)
"""),
    ('        gate = replay_projection_family(hc_prefix, "up", lowrank, gate)\n', """        if trace_hc22:
            observe_target_layer("hc22.up", gate)
"""),
):
    if anchor not in body:
        raise SystemExit(f"missing HyperConnection trace anchor {anchor!r}")
    if args.attention:
        inserted = inserted.replace("hc22", "attn_hc1").replace(
            ".layers.22.attn_hyper_connection.", ".layers.1.attn_hyper_connection."
        )
    elif args.layer in (1, 39):
        inserted = inserted.replace("hc22", f"hc{args.layer}").replace(
            ".layers.22.attn_hyper_connection.", f".layers.{args.layer}.mlp_hyper_connection."
        )
    body = body.replace(anchor, inserted + anchor, 1)

code = code[:start] + body + code[end:]
compile(code, str(output), "exec")
with output.open("x") as stream:
    stream.write(code)
