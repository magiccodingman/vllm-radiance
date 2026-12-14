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
    return before + marker + body + end + after


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    patched = stage(args.source.read_bytes())
    compile(patched, str(args.output), "exec")
    with args.output.open("x") as stream:
        stream.write(patched)
