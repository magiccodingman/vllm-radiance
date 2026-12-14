"""Add passive expert-module boundary captures to the pinned layer-18 replay."""
import hashlib
import sys
from pathlib import Path

source, output = map(Path, sys.argv[1:])
raw = source.read_bytes()
if hashlib.sha256(raw).hexdigest() != "1e273bad1522d8c04dc3c7ccdeaeff3a4bb633e05059d2de13a6dc74b612299f":
    raise SystemExit("unexpected Qwen4 layer-18 replay source")
code = raw.decode()
anchor = "        self.n_shared_experts = int(config.shared_expert_intermediate_size > 0)\n"
if code.count(anchor) != 1:
    raise SystemExit("unexpected Qwen4 sparse expert constructor")
code = code.replace(anchor, anchor + """
        if prefix.endswith(".layers.18.mlp"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            def capture_gate(_module, _inputs, output):
                observe_target_layer("mlp18.router_logits", output[0] if isinstance(output, tuple) else output)

            def capture_shared(_module, _inputs, output):
                observe_target_layer("mlp18.shared_output", output)

            def capture_experts(_module, _inputs, kwargs, output):
                observe_target_layer("mlp18.experts_input", kwargs["hidden_states"])
                observe_target_layer("mlp18.experts_output", output)

            self.gate.register_forward_hook(capture_gate)
            if self.shared_expert is not None:
                self.shared_expert.register_forward_hook(capture_shared)
            self.experts.register_forward_hook(capture_experts, with_kwargs=True)
""")
compile(code, str(output), "exec")
with output.open("x") as stream:
    stream.write(code)
