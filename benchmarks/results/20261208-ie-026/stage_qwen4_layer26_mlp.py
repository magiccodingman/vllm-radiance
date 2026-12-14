"""Reuse the split-expert captures at layer 26 without altering earlier replays."""
import hashlib
import sys
from pathlib import Path

model_source, model_output, runner_source, runner_output = map(Path, sys.argv[1:])


def read_pinned(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise SystemExit(f"unexpected source identity: {path.name}")
    return raw.decode()


model = read_pinned(model_source, "bf235a9ef80092b4206f220b05c54e7cc74560270652dca5e6e28a910b5cda88")
start = model.index('        if prefix.endswith(".layers.21.mlp"):\n')
stop = model.index("        if _RADIANCE_QWEN4_INVARIANT_KV:\n", start)
trace = model[start:stop].replace(".layers.21.mlp", ".layers.26.mlp").replace("mlp21.", "mlp26.")
trace = trace.replace("replay_shared_gate_up(21,", "replay_shared_gate_up(26,")
model = model[:stop] + trace + model[stop:]
sample = "if layer_idx < 4 or layer_idx in (13, 26, 28):"
if model.count(sample) != 1:
    raise SystemExit("unexpected decoder sample set")
model = model.replace(sample, "if layer_idx < 4 or layer_idx in (13, 26):")

runner = read_pinned(runner_source, "e034244c73a00d027efd1bc22fd6e2f629789a92597c853aea97d8bd906425de")
runner = runner.replace('".layers.21.mlp.experts"', '".layers.26.mlp.experts"').replace(
    '"mlp21.routed_before_combine"', '"mlp26.routed_before_combine"'
)
for code, output in ((model, model_output), (runner, runner_output)):
    compile(code, str(output), "exec")
    with output.open("x") as stream:
        stream.write(code)
