"""Attach the bounded raw-operand hook to a pinned passive GDN source."""

import argparse
from pathlib import Path

from stage_qwen4_gdn29 import stage


def stage_layer5(source, component):
    if component == "out-reference":
        anchor = '                capture_gdn_operands(5, input_parallel, self.weight, output_parallel, kind="out")\n'
        hook = """                from vllm.v1.worker.gpu.radiance_grouped_observer import replay_gdn5_output_reference

                output_parallel = replay_gdn5_output_reference(input_parallel, output_parallel)
"""
        return stage(source, "08b15cfb5ffe4ddef6057c642908e20e538ec33046d2f34e7d7bae6f2667e4df",
                     ((anchor, anchor + hook, 1),))

    if component == "qkvz-reference":
        anchor = "                capture_gdn_operands(5, hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz)\n"
        hook = """                from vllm.v1.worker.gpu.radiance_grouped_observer import replay_gdn5_qkvz_reference

                projected_states_qkvz = replay_gdn5_qkvz_reference(hidden_states, projected_states_qkvz)
"""
        return stage(source, "4db0900379fc13f1d5a21479d4bfffa02dbfc64b2bd6c8165b5046328f6b0145",
                     ((anchor, anchor + hook, 1),))

    if component == "decoder":
        edits = []
        for site, value in (("input", "hidden_states"), ("attention_input", "block_input"),
                            ("attention_result", "attn_out"), ("mlp_input", "block_input"),
                            ("mlp_result", "mlp_out")):
            anchor = f'        if self.layer_idx == 4:\n            observe_target_layer("layer4.{site}", {value})\n'
            edits.append((anchor, anchor + anchor.replace("== 4", "== 5").replace("layer4.", "layer5."), 1))
        return stage(source, "e025282f452c19590d42ed3fbd90e25de5c79f8c48e59648ce581b64bb7eced9", edits)
    if component == "gdn":
        anchor = "'.layers.1.linear_attn'))"
        prefix = '                site_prefix = "gdn1."\n'
        capture = "            from vllm.v1.worker.gpu.radiance_grouped_observer import replay_projection_family\n"
        hook = """            if self.prefix.endswith(".layers.5.linear_attn"):
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_gdn_operands

                capture_gdn_operands(5, hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz)
"""
        return stage(source, "10c26cf6af3a8a20ca5c29a136e45a7e99a54507db58a147c1b53ecb53542d24", (
            (anchor, "'.layers.1.linear_attn', '.layers.5.linear_attn'))", 3),
            (prefix, prefix + '            if self.prefix.endswith(".layers.5.linear_attn"):\n                site_prefix = "gdn5."\n', 2),
            (capture, hook + capture, 1),
        ))
    before = '        trace_gdn_four = self.prefix.endswith(".layers.4.linear_attn.out_proj")\n'
    after = '        if trace_qsa:\n            observe_target_layer("qsa.out_reduced", output)\n'
    local = """        trace_gdn_five = self.prefix.endswith(".layers.5.linear_attn.out_proj")
        if trace_gdn_five:
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_gdn_operands, observe_target_layer

            observe_target_layer("gdn5.out_local", output_parallel)
            if bias_ is None:
                capture_gdn_operands(5, input_parallel, self.weight, output_parallel, kind="out")

"""
    return stage(source, "2f8ed9e5fa7706d12a1d406e4177fbbf23b0e7d79a6ae04099efc2268272fd36", (
        (before, local + before, 1),
        (after, after + '        if trace_gdn_five:\n            observe_target_layer("gdn5.out_reduced", output)\n', 1),
    ))


def stage_layer6(source, component):
    if component == "qkvz-reference":
        anchor = "                capture_gdn_operands(6, hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz)\n"
        hook = """                from vllm.v1.worker.gpu.radiance_grouped_observer import replay_gdn_qkvz_reference

                projected_states_qkvz = replay_gdn_qkvz_reference(6, hidden_states, projected_states_qkvz)
"""
        return stage(source, "4544f6a40cb646a9eb4645969a8fba19d3271c984e3dd808add7927deb745ea9",
                     ((anchor, anchor + hook, 1),))

    return stage_gdn_frontier(source, component, 6)


def stage_packed_reference(source, layer):
    digest = {
        8: "10ff82411016a042316dfc55c208d40047672d0e749dc0c6f661139e4e61d75c",
        14: "c9342a9f67999b127ed32fe49292491b2ed93995042c4b47070ad8b22dcb54d3",
        13: "88e5b37fa1e3e2dad4d21640c37f77415eb11e948a1a620f11acf9f108c6c676",
        12: "6195110db943873a4088ba7236ee36804352d7959957880b7a5eb65175c8780b",
        10: "663b8585f4068be47c83abe133a506a59493aad064a61890e53c7a9023bb1f84",
    }[layer]
    anchor = f"                capture_gdn_operands({layer}, hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz)\n"
    hook = f"""                from vllm.v1.worker.gpu.radiance_grouped_observer import replay_gdn_qkvz_reference

                projected_states_qkvz = replay_gdn_qkvz_reference({layer}, hidden_states, projected_states_qkvz)
"""
    return stage(source, digest, ((anchor, anchor + hook, 1),))


def stage_layer10_boundaries(source):
    edits = []
    for site, value in (("input", "hidden_states"), ("attention_input", "block_input"),
                        ("attention_result", "attn_out"), ("mlp_input", "block_input"),
                        ("mlp_result", "mlp_out")):
        anchor = f'        if self.layer_idx == 8:\n            observe_target_layer("layer8.{site}", {value})\n'
        edits.append((anchor, anchor + anchor.replace("== 8", "== 10").replace("layer8.", "layer10."), 1))
    return stage(source, "9ea9fa70e3aa77558c418ce725519d7bb0851b1f8fb7b8376398065d39c55783", edits)


def stage_layer12_norm(source):
    anchor = "        core_attn_out = self.norm(core_attn_out, z)\n"
    hook = """        trace_norm12 = self.prefix.endswith(".layers.12.linear_attn")
        if trace_norm12:
            norm_input12 = core_attn_out
""" + anchor + """        if trace_norm12:
            from vllm.v1.worker.gpu.radiance_grouped_observer import replay_gdn_norm

            core_attn_out = replay_gdn_norm(self.norm, norm_input12, z, core_attn_out, layer=12)
"""
    return stage(source, "b741165de244acdd3c903127ccc8550f3f3fd11cbb9db792a136a725877f07d2",
                 ((anchor, hook, 1),))


def stage_output_reference(source, layer):
    digest = {
        8: "78550f52f135e7aea2e4e6f968cb634bd54afd187675f1eb12c8b57ad586b456",
        14: "a8b2d4a8a6cd635fa295f7392c14414178df0f9a3ed05f5f6b766eb1b8d40473",
        12: "a6a9f6639927851428b0b2cde04fbcd0059ec41ae13a995edc7743220d6faa0e",
        10: "2c2f5c4c4017defcb7570fb01bdae202d0d91358f436a51ad2d091ce88ede5b2",
    }[layer]
    anchor = f'                capture_gdn_operands({layer}, input_parallel, self.weight, output_parallel, kind="out")\n'
    hook = f"""                from vllm.v1.worker.gpu.radiance_grouped_observer import replay_gdn_output_reference

                output_parallel = replay_gdn_output_reference({layer}, input_parallel, output_parallel)
"""
    return stage(source, digest, ((anchor, anchor + hook, 1),))


def stage_gdn_frontier(source, component, layer):
    previous, decoder_digest, gdn_digest, linear_digest = {
        6: (5, "45dd6885624743fd6c53d9dbe2044a6804ab4b4a5aeb02d635fdae41fafead1d",
            "8bd0769dc78067900fc0b795bd3b1a056bb77125865d7eea1e7d014f853e6696",
            "78b53f8d61e353b5bde0b6c0b2b269b43ed850fc9b9491d9b2a5ef1506fa5da9"),
        8: (6, "3aef8d7de5b53d6549cb2ac8c9be6e4d07eecbb559470e3c7f02efcc38f1ecf1",
            "0f7758caa5a94663dd95b25b8dc29f292ddd4983c7a73bb5e1c0f15fe5f878cb",
            "7e2e5076e5b77895efe6dfa9bf556391cf2af98b752f546112bc890c75eb3c36"),
        10: (8, "unused",
             "fe5f6cf72683bf1194f0690565e88045bfd96cc06b701a754723c5ee6ea68fb2",
             "78550f52f135e7aea2e4e6f968cb634bd54afd187675f1eb12c8b57ad586b456"),
        12: (10, "a8aa3fcaaa2a801dbda6ec468910a54dcde14f7fcd60b957e1cf34bfa1f573fe",
             "9cdd1f54bdc6ce4a104bb2d3021c2fc23937ec7a5fa7f96762921896d5a0c785",
             "61c5cdd31c36f84b0cc06505367e3f69537d4f7417ad424f4c678bf9f4e0196d"),
        13: (12, "unused",
             "9e6b1550b9201a48ffbf0e50105381fb6ea9f38adcbe7264f588c5eea215bf77",
             "ddffe02437d04d5baeb9b48a2830d3d215c23d2629b50a8dbc223d1d7c00b687"),
        14: (12, "a2153af6a7f433d5182c443b475edf1ae94d1ec0346b3f42c368f005a8a5c8ce",
             "57f6eed3ec0cf06ad892d07ddec77764e511ed487a64b30b98e9fc73658bbc0c",
             "7f0564b8fc66636c3ad86badbc75611594a9ebb5cde71a2c5255eb22f9ebbd6c"),
    }[layer]
    if component == "decoder":
        edits = []
        for site, value in (("input", "hidden_states"), ("attention_input", "block_input"),
                            ("attention_result", "attn_out"), ("mlp_input", "block_input"),
                            ("mlp_result", "mlp_out")):
            anchor = f'        if self.layer_idx == {previous}:\n            observe_target_layer("layer{previous}.{site}", {value})\n'
            new = anchor.replace(f"== {previous}", f"== {layer}").replace(f"layer{previous}.", f"layer{layer}.")
            edits.append((anchor, anchor + new, 1))
        return stage(source, decoder_digest, edits)
    if component == "gdn":
        anchor = f"'.layers.{previous}.linear_attn'))"
        prefix = f'                site_prefix = "gdn{previous}."\n'
        capture = "            from vllm.v1.worker.gpu.radiance_grouped_observer import replay_projection_family\n"
        hook = f"""            if self.prefix.endswith(".layers.{layer}.linear_attn"):
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_gdn_operands

                capture_gdn_operands({layer}, hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz)
"""
        if layer == 13:
            return stage(source, gdn_digest, ((capture, hook + capture, 1),))
        return stage(source, gdn_digest, (
            (anchor, f"'.layers.{previous}.linear_attn', '.layers.{layer}.linear_attn'))", 3),
            (prefix, prefix + f'            if self.prefix.endswith(".layers.{layer}.linear_attn"):\n                site_prefix = "gdn{layer}."\n', 2),
            (capture, hook + capture, 1),
        ))
    before = '        trace_gdn_four = self.prefix.endswith(".layers.4.linear_attn.out_proj")\n'
    after = '        if trace_gdn_five:\n            observe_target_layer("gdn5.out_reduced", output)\n'
    trace = {6: "trace_gdn_six", 8: "trace_gdn_eight", 10: "trace_gdn_ten", 12: "trace_gdn_twelve", 13: "trace_gdn_thirteen", 14: "trace_gdn_fourteen"}[layer]
    local = f"""        {trace} = self.prefix.endswith(".layers.{layer}.linear_attn.out_proj")
        if {trace}:
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_gdn_operands, observe_target_layer

            observe_target_layer("gdn{layer}.out_local", output_parallel)
            if bias_ is None:
                capture_gdn_operands({layer}, input_parallel, self.weight, output_parallel, kind="out")

"""
    return stage(source, linear_digest, (
        (before, local + before, 1),
        (after, after + f'        if {trace}:\n            observe_target_layer("gdn{layer}.out_reduced", output)\n', 1),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layer", type=int, choices=(2, 29, 30), default=29)
    parser.add_argument("--projection", choices=("qkvz", "out"), default="qkvz")
    parser.add_argument("--layer2-convolution", action="store_true")
    parser.add_argument("--layer2-output-reference", action="store_true")
    parser.add_argument("--layer5-probe", choices=("decoder", "gdn", "linear", "qkvz-reference", "out-reference"))
    parser.add_argument("--layer6-probe", choices=("decoder", "gdn", "linear", "qkvz-reference"))
    parser.add_argument("--layer8-probe", choices=("decoder", "gdn", "linear", "qkvz-reference", "out-reference"))
    parser.add_argument("--layer10-boundaries", action="store_true")
    parser.add_argument("--layer10-probe", choices=("gdn", "linear", "qkvz-reference", "out-reference"))
    parser.add_argument("--layer12-probe", choices=("decoder", "gdn", "linear", "qkvz-reference", "norm", "out-reference"))
    parser.add_argument("--layer13-probe", choices=("gdn", "linear", "qkvz-reference"))
    parser.add_argument("--layer14-probe", choices=("decoder", "gdn", "linear", "qkvz-reference", "out-reference"))
    args = parser.parse_args()
    if args.layer14_probe:
        if args.layer14_probe == "out-reference":
            with args.output.open("x") as stream:
                stream.write(stage_output_reference(args.source, 14))
            return
        staged = (stage_packed_reference(args.source, 14) if args.layer14_probe == "qkvz-reference"
                  else stage_gdn_frontier(args.source, args.layer14_probe, 14))
        with args.output.open("x") as stream:
            stream.write(staged)
        return
    if args.layer13_probe:
        staged = (stage_packed_reference(args.source, 13) if args.layer13_probe == "qkvz-reference"
                  else stage_gdn_frontier(args.source, args.layer13_probe, 13))
        with args.output.open("x") as stream:
            stream.write(staged)
        return
    if args.layer12_probe:
        if args.layer12_probe == "qkvz-reference":
            staged = stage_packed_reference(args.source, 12)
        elif args.layer12_probe == "out-reference":
            staged = stage_output_reference(args.source, 12)
        elif args.layer12_probe == "norm":
            staged = stage_layer12_norm(args.source)
        else:
            staged = stage_gdn_frontier(args.source, args.layer12_probe, 12)
        with args.output.open("x") as stream:
            stream.write(staged)
        return
    if args.layer10_probe:
        if args.layer10_probe == "qkvz-reference":
            staged = stage_packed_reference(args.source, 10)
        elif args.layer10_probe == "out-reference":
            staged = stage_output_reference(args.source, 10)
        else:
            staged = stage_gdn_frontier(args.source, args.layer10_probe, 10)
        with args.output.open("x") as stream:
            stream.write(staged)
        return
    if args.layer10_boundaries:
        with args.output.open("x") as stream:
            stream.write(stage_layer10_boundaries(args.source))
        return
    if args.layer8_probe:
        if args.layer8_probe == "qkvz-reference":
            source = stage_packed_reference(args.source, 8)
        elif args.layer8_probe == "out-reference":
            source = stage_output_reference(args.source, 8)
        else:
            source = stage_gdn_frontier(args.source, args.layer8_probe, 8)
        with args.output.open("x") as stream:
            stream.write(source)
        return
    if args.layer6_probe:
        source = stage_layer6(args.source, args.layer6_probe)
        with args.output.open("x") as stream:
            stream.write(source)
        return
    if args.layer5_probe:
        source = stage_layer5(args.source, args.layer5_probe)
        with args.output.open("x") as stream:
            stream.write(source)
        return
    if args.layer2_output_reference and (args.layer, args.projection) != (2, "out"):
        parser.error("the output reference requires layer 2 output projection")
    if args.layer2_convolution and args.layer != 2:
        parser.error("the convolution intervention requires layer 2")
    if args.projection == "out":
        digests = {
            2: "921d1935fb28c70015eddef40122d8956f191dfc5fd8663361eac8a052363c88",
            30: "9549494d351448f42a218fc46c91f8076bcab6f56ed073c173d1266fc9d64700",
        }
        if args.layer not in digests:
            parser.error("output projection capture requires a pinned layer-2 or layer-30 source")
        prefix = "gdn" if args.layer == 2 else "gdn30"
        anchor = f'            observe_target_layer("{prefix}.out_local", output_parallel)\n'
        hook = (
            "            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_gdn_operands\n\n"
            "            if bias_ is None:\n"
            f'                capture_gdn_operands({args.layer}, input_parallel, self.weight, output_parallel, kind="out")\n'
        )
        if args.layer2_output_reference:
            hook += (
                "                from vllm.v1.worker.gpu.radiance_grouped_observer import replay_gdn2_output_reference\n"
                "                output_parallel = replay_gdn2_output_reference(input_parallel, output_parallel)\n"
            )
        source = stage(args.source, digests[args.layer], ((anchor, anchor + hook, 1),))
        with args.output.open("x") as stream:
            stream.write(source)
        return
    anchor = "            from vllm.v1.worker.gpu.radiance_grouped_observer import replay_projection_family\n"
    observer = '''            if self.prefix.endswith(".layers.29.linear_attn"):
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_gdn29_operands

                capture_gdn29_operands(
                    hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz,
                )
'''
    digest = "4ee020e1cba8c5a237b8a2c40bdfec5c485c4955011cacef348fc6f67aa700be"
    if args.layer == 2:
        digest = "b2ede10b1525f02530740c3446abb20fa63f65cd370a9ad4b991b52c3b720b5b"
        observer = observer.replace(".layers.29.", ".layers.2.").replace(
            "capture_gdn29_operands", "capture_gdn_operands"
        ).replace("                    hidden_states,", "                    2, hidden_states,")
    if args.layer == 30:
        digest = "310f8d75f5620b5e5f2d3ee70ebdeea9bacc1d418e1300d227f067ef50dd9b7c"
        observer = observer.replace(".layers.29.", ".layers.30.").replace(
            "capture_gdn29_operands", "capture_gdn_operands"
        ).replace("                    hidden_states,", "                    30, hidden_states,")
    edits = [(anchor, observer + anchor, 1)]
    if args.layer2_convolution:
        conv = "            mixed_qkv_spec = causal_conv1d_update(\n                mixed_qkv_spec,\n"
        hook = """            from vllm.v1.worker.gpu.radiance_grouped_observer import replay_gdn2_convolution

            mixed_qkv_spec = replay_gdn2_convolution(
                causal_conv1d_update,
                self,
                mixed_qkv_spec,
"""
        edits.append((conv, hook, 1))
    source = stage(args.source, digest, edits)
    with args.output.open("x") as stream:
        stream.write(source)


if __name__ == "__main__":
    main()
