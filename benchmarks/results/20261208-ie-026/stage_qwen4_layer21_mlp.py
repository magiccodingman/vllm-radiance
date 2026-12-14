"""Move the bounded MLP capture to layer 21 while carrying the layer-18 replay."""
import hashlib
import sys
from pathlib import Path

model_source, model_output, runner_source, runner_output = map(Path, sys.argv[1:])


def read_pinned(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise SystemExit(f"unexpected source identity: {path.name}")
    return raw.decode()


model = read_pinned(model_source, "3f6661406856b3a85ad754d71671b5db88b4c0cd5eaad004ed413e7ee567587b")
start = model.index('        if prefix.endswith(".layers.18.mlp"):\n')
stop = model.index("        if _RADIANCE_QWEN4_INVARIANT_KV:\n", start)
prior = model[start:stop]
first = prior.index("                def capture_gate_up(")
last = prior.index("                self.shared_expert.down_proj.register_forward_pre_hook", first)
trace = (
    prior[:first]
    + """                def capture_gate_up(_module, inputs, output):
                    from vllm.v1.worker.gpu.radiance_grouped_observer import replay_shared_gate_up

                    projected, bias = output
                    replayed = replay_shared_gate_up(21, inputs[0], projected)
                    observe_target_layer("mlp18.shared_gate_up", replayed)
                    if replayed is not projected:
                        return replayed, bias

                self.shared_expert.gate_up_proj.register_forward_hook(capture_gate_up)
"""
    + prior[last:]
).replace(".layers.18.mlp", ".layers.21.mlp").replace("mlp18.", "mlp21.")
carry = '''        if prefix.endswith(".layers.18.mlp") and self.shared_expert is not None:
            def carry_gate_up(_module, inputs, output):
                from vllm.v1.worker.gpu.radiance_grouped_observer import replay_layer18_shared_gate_up

                projected, bias = output
                replayed = replay_layer18_shared_gate_up(inputs[0], projected)
                if replayed is not projected:
                    return replayed, bias

            self.shared_expert.gate_up_proj.register_forward_hook(carry_gate_up)
'''
model = model[:start] + carry + trace + model[stop:]
runner = read_pinned(runner_source, "fd817966326be6b4232db0e98328b272f05afda726299c8816f709771672876e")
runner = runner.replace('".layers.18.mlp.experts"', '".layers.21.mlp.experts"').replace(
    '"mlp18.routed_before_combine"', '"mlp21.routed_before_combine"'
)
for code, output in ((model, model_output), (runner, runner_output)):
    compile(code, str(output), "exec")
    with output.open("x") as stream:
        stream.write(code)
