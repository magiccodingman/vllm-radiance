"""Stage a pinned resident decoder boundary tap without changing model arithmetic."""

import argparse
from hashlib import sha256
from pathlib import Path


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--layer", type=int, choices=(1, 2, 29, 31, 33, 39), default=29)
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--final-mixer", action="store_true")
mode.add_argument("--layer1-ple", action="store_true")
mode.add_argument("--layer1-ple-operations", action="store_true")
args = parser.parse_args()
digests = {
    1: "03a49fb164e8f800fa5854b0aaa06f62dfe261d7519a9c20a7f1c6f216c108c5",
    2: "8ec33db80f223d43f3989945cf695c82861f7e5904f3c210ad57fed939b23eec",
    29: "36532fb53af74af8660ae75684f4e01a29cd3d443658f83e8901256e95dfdb53",
    31: "21d85d7ccbd45ff243074d3fadbf6a93aa7fb4ba45d873f6067dbcf69205d94e",
    33: "e3ae41b901d88e599211fef1d2323d37e3ccd42fc703f827ce80dd899c98edd7",
    39: "d525f23763b5b33e2fb93bdb06d53a178791349d0438726ad9c2e882e55bf852",
}
function = f"captures_layer{args.layer}_boundary"
raw = args.source.read_bytes()
expected = ("e8430b23bf93b783cff87860d0bc7a9b63c1c3cff73ebb4ee66163bc64c953a9"
            if args.final_mixer else digests[args.layer])
if args.layer1_ple:
    expected = "dc1350673237b077fc8ef7e310440755f9e426f97fab1f44cd0e33738beb5986"
if args.layer1_ple_operations:
    expected = "81c716e0207715a306300babb6c66e49ca49202644fa20d9a43619a953bc0d56"
if sha256(raw).hexdigest() != expected:
    raise ValueError("Unexpected resident decoder observer identity")
source = raw.decode()
if args.final_mixer:
    anchor = """        multi_hidden, sample_hidden_states, _ = final_mixer.combine_and_mix(
            hidden_states, block_output, injection
        )
"""
    if source.count(anchor) != 1:
        raise ValueError("Unexpected final mixer call")
    source = source.replace(anchor, """        if captures_final_mixer_boundary():
            observe_target_layer("final.residual_in", hidden_states)
            observe_target_layer("final.block_in", block_output)
            observe_target_layer("final.injection_in", injection)
""" + anchor + """        if captures_final_mixer_boundary():
            observe_target_layer("final.multistream", multi_hidden)
            observe_target_layer("final.sample", sample_hidden_states)
""")
    anchor = "        final_mixer = self.hyper_connection_mixer\n"
    if source.count(anchor) != 1:
        raise ValueError("Unexpected final mixer declaration")
    source = source.replace(anchor, (
        "        from vllm.v1.worker.gpu.radiance_grouped_observer import (\n"
        "            captures_final_mixer_boundary, observe_target_layer,\n"
        "        )\n" + anchor
    ))
elif args.layer1_ple_operations:
    # Reuse the historical internal PLE tap boundaries with resident focal rows.
    anchors = (
        ("        embeddings = self.ple_embedding(input_ids, query_start_loc, ngram_context)\n", ()),
        ("        kv, _ = self.kv_proj(embeddings)\n", (("embedding", "embeddings"),)),
        ("        gated_output, conv_input = torch.ops.vllm.qwen4_exp_ple_gate(\n",
         (("key", "key"), ("value", "value"))),
        ("        # The short-conv op is a piecewise-graph splitting op: state routing\n",
         (("gated", "gated_output"), ("conv_input", "conv_input"))),
    )
    for anchor, sites in anchors:
        if source.count(anchor) != 1:
            raise ValueError(f"Unexpected PLE operation anchor: {anchor.strip()}")
        if not sites:
            hook = (
                "        from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer\n"
                '        watch_ple = ".layers.1." in "." + self.prefix\n'
            )
        else:
            hook = "        if watch_ple:\n" + "".join(
                f'            observe_target_layer("ple1.{site}", {tensor})\n'
                for site, tensor in sites
            )
        source = source.replace(anchor, hook + anchor)
    anchor = "        kv, _ = self.kv_proj(embeddings)\n"
    source = source.replace(anchor, anchor + (
        "        if watch_ple:\n"
        "            from vllm.v1.worker.gpu.radiance_grouped_observer import (capture_ple1_operands, replay_ple1_reference)\n"
        "            capture_ple1_operands(embeddings, self.kv_proj.weight, kv)\n"
        "            kv = replay_ple1_reference(embeddings, kv)\n"
    ))
elif args.layer1_ple:
    before = "            if input_ids is None or query_start_loc is None or ngram_context is None:\n"
    after = '        if observe_first_layer:\n            observe_target_layer("after_ple", hidden_states)\n'
    for anchor, site in ((before, "before"), (after, "after")):
        if source.count(anchor) != 1:
            raise ValueError(f"Unexpected PLE anchor: {site}")
        indent = " " * (12 if site == "before" else 8)
        source = source.replace(anchor, indent + "if self.layer_idx == 1:\n"
                                + indent + f'    observe_target_layer("ple1.{site}", hidden_states)\n'
                                + anchor)
else:
    for site, tensor in (
        ("attention_input", "block_input"), ("attention_result", "attn_out"),
        ("mlp_input", "block_input"),
    ):
        prior = {1: 3, 2: 1, 29: 28, 31: 30, 33: 31, 39: 33}[args.layer]
        spaces = " " * (12 if prior in (3, 28) else 16)
        anchor = f'{spaces}observe_target_layer("layer{prior}.{site}", {tensor})\n'
        if source.count(anchor) != 1:
            raise ValueError(f"Unexpected layer boundary anchor: {site}")
        source = source.replace(anchor, anchor + (
            f'        if self.layer_idx == {args.layer}:\n'
            f'            from vllm.v1.worker.gpu.radiance_grouped_observer import {function}\n'
            f'            if {function}():\n'
            f'                observe_target_layer("layer{args.layer}.{site}", {tensor})\n'
        ))
compile(source, str(args.output), "exec")
with args.output.open("x") as output:
    output.write(source)
