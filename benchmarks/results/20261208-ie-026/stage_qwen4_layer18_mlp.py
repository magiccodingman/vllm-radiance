"""Add passive expert-module boundary captures to the pinned layer-18 replay."""
import hashlib
import sys
from pathlib import Path

source, output = map(Path, sys.argv[1:3])
runner_paths = tuple(map(Path, sys.argv[3:]))
if len(runner_paths) not in (0, 2):
    raise SystemExit("supply both stock and staged MoE runner paths")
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
if runner_paths:
    anchor = "                self.shared_expert.register_forward_hook(capture_shared)\n"
    if code.count(anchor) != 1:
        raise SystemExit("unexpected shared expert hook anchor")
    code = code.replace(anchor, anchor + """
                def shared_stage(site):
                    def capture(_module, _inputs, output):
                        observe_target_layer(site, output[0] if isinstance(output, tuple) else output)
                    return capture

                def capture_gate_up(_module, inputs, output):
                    from vllm.v1.worker.gpu.radiance_grouped_observer import replay_layer18_shared_gate_up

                    projected, bias = output
                    replayed = replay_layer18_shared_gate_up(inputs[0], projected)
                    observe_target_layer("mlp18.shared_gate_up", replayed)
                    if replayed is not projected:
                        return replayed, bias

                self.shared_expert.gate_up_proj.register_forward_hook(capture_gate_up)
                self.shared_expert.down_proj.register_forward_pre_hook(
                    lambda _module, inputs: observe_target_layer("mlp18.shared_down_input", inputs[0])
                )
                self.shared_expert.down_proj.register_forward_hook(shared_stage("mlp18.shared_down"))
                self.shared_expert.expert_gate.register_forward_hook(shared_stage("mlp18.shared_gate"))
""")
    runner_source, runner_output = runner_paths
    runner_raw = runner_source.read_bytes()
    if hashlib.sha256(runner_raw).hexdigest() != "3dd19a101628de463300d1193f481cfc3f971395608e617095ae460ec0960fa1":
        raise SystemExit("unexpected MoE runner source")
    runner = runner_raw.decode()
    anchor = "        fused_output = cast(torch.Tensor, fused_output)\n"
    if runner.count(anchor) != 1:
        raise SystemExit("unexpected routed output anchor")
    runner = runner.replace(anchor, anchor + """
        if self.layer_name.endswith(".layers.18.mlp.experts"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            observe_target_layer("mlp18.routed_before_combine", fused_output)
""")
    compile(runner, str(runner_output), "exec")
    with runner_output.open("x") as stream:
        stream.write(runner)
compile(code, str(output), "exec")
with output.open("x") as stream:
    stream.write(code)
