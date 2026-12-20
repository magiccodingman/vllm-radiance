"""Stage pre-insert context K/V observation on the pinned DFlash model."""

import argparse
from hashlib import sha256
from pathlib import Path

SOURCE_SHA256 = "5e92a4f146db162db107bcf3c3cbb2834b06b32f139f55260fd7949e614537df"
ANCHOR = "        all_k_final = all_k_normed.view(L, num_ctx, nkv, hd)\n"
HOOK = """        from vllm.v1.worker.gpu.radiance_grouped_observer import observe_draft_context
        observe_draft_context(context_positions, all_k_final, all_v, context_slot_mapping)
"""


ATTENTION_TAPS = (
    ("        qkv, _ = self.qkv_proj(hidden_states)\n", "qkv_projection", "qkv"),
    ("        attn_output = self.attn(q, k, v)\n", "attention_kernel_output", "attn_output"),
)


def stage(source):
    if sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError("installed DFlash context model source changed")
    text = source.decode()
    if text.count(ANCHOR) != 1:
        raise ValueError("DFlash context insertion anchor moved")
    text = text.replace(ANCHOR, ANCHOR + HOOK)
    for anchor, name, args in ATTENTION_TAPS:
        if text.count(anchor) != 1:
            raise ValueError(f"DFlash attention anchor moved at {name}")
        tap = (
            '        if ".layers.40." in "." + self.attn.layer_name:\n'
            "            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_draft_layer\n"
            f'            observe_draft_layer(self.attn.layer_name, "{name}", {args})\n'
        )
        if name == "attention_kernel_output":
            inputs = tap.replace('"attention_kernel_output", attn_output', '"attention_kernel_inputs", q, k, v')
            text = text.replace(anchor, inputs + anchor + tap)
        else:
            text = text.replace(anchor, anchor + tap)
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    patched = stage(args.source.read_bytes())
    compile(patched, str(args.output), "exec")
    with args.output.open("x") as stream:
        stream.write(patched)
