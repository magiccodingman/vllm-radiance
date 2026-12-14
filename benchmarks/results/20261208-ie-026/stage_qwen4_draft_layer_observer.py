"""Stage layer boundaries and first-layer arithmetic for the pinned DFlash2 model."""

import argparse
from hashlib import sha256
from pathlib import Path

SOURCE_SHA256 = "ad979f22cd9bfeae8ee4ba640ac4f26f319264f915e8af869f693c5b9363137f"
ANCHORS = (
    ("        if residual is None:\n", "embedding", "hidden_states", True),
    ("        hidden_states, coefficients = self.attention_conv.prepare(hidden_states)\n",
     "attention_conv", "hidden_states, coefficients", False),
    ("        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)\n",
     "attention_projected", "hidden_states", False),
    ("        hidden_states = self.attention_conv.finish(hidden_states, coefficients)\n",
     "attention_finish", "hidden_states", False),
    ("        hidden_states, coefficients = self.mlp_conv.prepare(hidden_states)\n",
     "mlp_conv", "hidden_states, coefficients", False),
    ("        hidden_states = self.mlp(hidden_states)\n", "mlp_projected", "hidden_states", False),
    ("        hidden_states = self.mlp_conv.finish(hidden_states, coefficients)\n",
     "layer_output", "hidden_states, residual", False),
)


def stage(source):
    if sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError("installed DFlash2 decoder source changed")
    before, marker, rest = source.decode().partition("class DFlash2Qwen3DecoderLayer(")
    if not marker:
        raise ValueError("DFlash2 decoder class missing")
    body, end, after = rest.partition("\n\n@triton.jit")
    if not end:
        raise ValueError("DFlash2 decoder class boundary changed")
    for anchor, stage_name, args, insert_before in ANCHORS:
        if body.count(anchor) != 1:
            raise ValueError(f"DFlash2 layer anchor moved for {stage_name}")
        call = (f'        observe_draft_layer(layer_name, "{stage_name}", {args})\n')
        if stage_name == "embedding":
            call = ("        from vllm.v1.worker.gpu.radiance_grouped_observer import observe_draft_layer\n"
                    "        layer_name = self.self_attn.attn.layer_name\n"
                    '        trace_first = ".layers.40." in "." + layer_name\n'
                    "        if trace_first:\n    " + call)
        elif stage_name != "layer_output":
            call = "        if trace_first:\n    " + call
        body = body.replace(anchor, call + anchor if insert_before else anchor + call)
    prepare = "        hidden_states, coefficients = self.attention_conv.prepare(hidden_states)\n"
    if body.count(prepare) != 1:
        raise ValueError("DFlash2 attention convolution preparation anchor moved")
    body = body.replace(prepare, """        if trace_first:
            observe_draft_layer(layer_name, "input_rmsnorm", hidden_states)
        hidden_states, coefficients = self.attention_conv.prepare(
            hidden_states, diagnostic_layer=layer_name if trace_first else None,
        )
""")
    method = """    def prepare(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coefficients = self.kernel_projection(hidden_states).reshape(
            hidden_states.shape[0], 2, self.taps, self.num_groups
        )
"""
    replacement = """    def prepare(
        self, hidden_states: torch.Tensor, *, diagnostic_layer: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if diagnostic_layer is None:
            projected = self.kernel_projection(hidden_states)
        else:
            from vllm.v1.worker.gpu.radiance_grouped_observer import project_draft_coefficients
            projected = project_draft_coefficients(self.kernel_projection, hidden_states, diagnostic_layer)
        coefficients = projected.reshape(hidden_states.shape[0], 2, self.taps, self.num_groups)
"""
    if before.count(method) != 1:
        raise ValueError("DFlash2 grouped convolution projection anchor moved")
    return before.replace(method, replacement) + marker + body + end + after


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    patched = stage(args.source.read_bytes())
    compile(patched, str(args.output), "exec")
    with args.output.open("x") as stream:
        stream.write(patched)
