"""Reuse the split-expert captures at layer 26 without altering earlier replays."""
import argparse
import hashlib
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
for operand in ("model_source", "model_output", "runner_source", "runner_output"):
    parser.add_argument(operand, type=Path)
sample_options = parser.add_mutually_exclusive_group()
sample_options.add_argument("--exits-26-31", action="store_true")
sample_options.add_argument("--boundary-28", action="store_true")
args = parser.parse_args()


def read_pinned(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise SystemExit(f"unexpected source identity: {path.name}")
    return raw.decode()


model = read_pinned(args.model_source, "bf235a9ef80092b4206f220b05c54e7cc74560270652dca5e6e28a910b5cda88")
start = model.index('        if prefix.endswith(".layers.21.mlp"):\n')
stop = model.index("        if _RADIANCE_QWEN4_INVARIANT_KV:\n", start)
trace = model[start:stop].replace(".layers.21.mlp", ".layers.26.mlp").replace("mlp21.", "mlp26.")
trace = trace.replace("replay_shared_gate_up(21,", "replay_shared_gate_up(26,")
model = model[:stop] + trace + model[stop:]
sample = "if layer_idx < 4 or layer_idx in (13, 26, 28):"
if model.count(sample) != 1:
    raise SystemExit("unexpected decoder sample set")
replacement = "if layer_idx < 4 or layer_idx in (13, 26):"
if args.exits_26_31:
    replacement = "if 26 <= layer_idx <= 31:"
if args.boundary_28:
    replacement = "if 26 <= layer_idx <= 28:"
    for name, tensor, previous_layer in (
        ("attention_input", "block_input", 26),
        ("attention_result", "attn_out", 26),
        ("mlp_input", "block_input", 26),
        ("mlp_result", "mlp_out", 13),
    ):
        anchor = (
            f"        if self.layer_idx == {previous_layer}:\n"
            f'            observe_target_layer("layer{previous_layer}.{name}", {tensor})\n'
        )
        if model.count(anchor) != 1:
            raise SystemExit(f"unexpected decoder boundary anchor: {name}")
        model = model.replace(anchor, anchor + anchor.replace(str(previous_layer), "28"))
model = model.replace(sample, replacement)

runner = read_pinned(args.runner_source, "e034244c73a00d027efd1bc22fd6e2f629789a92597c853aea97d8bd906425de")
runner = runner.replace('".layers.21.mlp.experts"', '".layers.26.mlp.experts"').replace(
    '"mlp21.routed_before_combine"', '"mlp26.routed_before_combine"'
)
for code, output in ((model, args.model_output), (runner, args.runner_output)):
    compile(code, str(output), "exec")
    with output.open("x") as stream:
        stream.write(code)
