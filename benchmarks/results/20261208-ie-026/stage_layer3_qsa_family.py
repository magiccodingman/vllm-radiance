"""Stage read-only QSA boundary observations against the installed source."""
import argparse
import ast
import hashlib
from pathlib import Path


def instrument(source, *, boundary_only=False, grouped_verifier=False, grouped_substitution=False):
    anchor = '        qkv, _ = self.qkv_proj(hidden_states)\n'
    if source.count(anchor) != 1:
        raise ValueError("ambiguous QSA projection anchor")
    first = source.index(anchor)
    head, body = source[:first], source[first:]
    observations = '''        def observe_qsa(stage, value):
            if ".layers.3." in self.layer_name:
                from ie026_qwen4_prefill_boundary import observe_attention_family
                observe_attention_family(stage, value, positions, layer=3, site="qsa")

        observe_qsa("input", hidden_states)
'''
    if grouped_verifier:
        observations = observations.replace(
            "from ie026_qwen4_prefill_boundary import observe_attention_family",
            "from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer",
        ).replace(
            'observe_attention_family(stage, value, positions, layer=3, site="qsa")',
            'observe_target_layer("qsa." + stage, value)',
        )
    capture = '''        observe_qsa("raw-qkv", qkv)
        if ".layers.3." in self.layer_name:
            from ie026_qwen4_prefill_boundary import intervene_layer3_qkv, retain_layer3_qsa_replay
            retain_layer3_qsa_replay(hidden_states, qkv, self.qkv_proj.weight, positions)
            intervene_layer3_qkv(hidden_states, qkv, self.qkv_proj.weight, positions)
'''
    if boundary_only or grouped_verifier:
        capture = '        observe_qsa("raw-qkv", qkv)\n'
    if grouped_substitution:
        if not grouped_verifier:
            raise ValueError("Grouped substitution requires the grouped verifier observer")
        capture += """        if ".layers.3." in self.layer_name:
            from vllm.v1.worker.gpu.radiance_grouped_observer import substitute_target_projection

            qkv = substitute_target_projection(
                hidden_states, qkv, site="qsa.qkv", rank=0, marker="target-qsa-substitution"
            )
"""
    body = observations + body.replace(anchor, anchor + capture, 1)
    anchor = "        num_tokens = hidden_states.shape[0]\n"
    body = body.replace(anchor, '        observe_qsa("effective-qkv", qkv)\n' + anchor, 1)
    anchor = "        q, k, v, gate = self._project_qkv_gate(qkv, positions)\n"
    if body.count(anchor) != 1:
        raise ValueError("ambiguous QSA prepare anchor")
    body = body.replace(anchor, anchor + ''.join(
        f'        observe_qsa("{stage}", {value})\n'
        for stage, value in (("query", "q"), ("key", "k"), ("value", "v"), ("gate", "gate"))
    ))
    for indent in ("            ", "        "):
        anchor = f"{indent}flat_output = attn_output.view(num_tokens, -1)\n"
        lines = body.splitlines(keepends=True)
        if lines.count(anchor) != 1:
            raise ValueError("ambiguous QSA attention output anchor")
        lines.insert(lines.index(anchor) + 1, f'{indent}observe_qsa("attention-result", flat_output)\n')
        body = "".join(lines)
        anchor = f"{indent}output, _ = self.o_proj(flat_output)\n"
        lines = body.splitlines(keepends=True)
        if lines.count(anchor) != 1:
            raise ValueError("ambiguous QSA output anchor")
        index = lines.index(anchor)
        lines[index:index + 1] = [
            f'{indent}observe_qsa("projection-input", flat_output)\n',
            anchor,
            f'{indent}observe_qsa("projection-output", output)\n',
        ]
        body = "".join(lines)
    result = head + body
    if grouped_verifier:
        anchor = "        assert query is not None\n        impl.forward(\n"
        if result.count(anchor) != 1:
            raise ValueError("ambiguous QSA transaction anchor")
        result = result.replace(anchor, """        assert query is not None
        if ".layers.3." in self.layer_name:
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            observe_target_layer("qsa.selected", selected)
            observe_target_layer("qsa.main-query", query)
        impl.forward(
""")
    ast.parse(result)
    return result


def stage_layer7(raw, component):
    digests = {
        "decoder": "f0ac04c3a80262060de90872c25ca8ca2125512a1c9c45d9ced97706b1f50aea",
        "qsa": "8634ca60f04cab87719912354b6e96c15aeafbd63a13a09054326e92b2068d87",
        "linear": "4d9759ef6d4d8c6142fd9674ad5bc1665fa137f5ebbe9410ac453b780b9beefb",
    }
    if hashlib.sha256(raw).hexdigest() != digests[component]:
        raise ValueError("unexpected layer-7 verifier source")
    source = raw.decode()
    if component == "decoder":
        edits = []
        for site, tensor in (("input", "hidden_states"), ("attention_input", "block_input"),
                             ("attention_result", "attn_out"), ("mlp_input", "block_input"),
                             ("mlp_result", "mlp_out")):
            old = f'        if self.layer_idx == 3:\n            observe_target_layer("layer3.{site}", {tensor})\n'
            edits.append((old, old + old.replace("== 3", "== 7").replace("layer3.", "layer7.")))
    elif component == "qsa":
        observe = '                observe_target_layer("qsa." + stage, value)\n'
        selected = '            observe_target_layer("qsa.main-query", query)\n'
        producer = '        observe_qsa("raw-qkv", qkv)\n'
        edits = [
            (observe, observe + """            if ".layers.7." in self.layer_name:
                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

                observe_target_layer("qsa7." + stage, value)
"""),
            (selected, selected + """        if ".layers.7." in self.layer_name:
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            observe_target_layer("qsa7.selected", selected)
            observe_target_layer("qsa7.main-query", query)
"""),
            (producer, producer + """        if ".layers.7." in self.layer_name and self.qkv_proj.bias is None:
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_qsa_operands

            capture_qsa_operands(7, hidden_states, self.qkv_proj.weight, qkv, kind="qkv")
"""),
        ]
    else:
        pre = '        trace_qsa = self.prefix.endswith(".layers.3.self_attn.o_proj")\n'
        post = '            observe_target_layer("qsa.out_reduced", output)\n'
        edits = [
            (pre, pre + """        trace_qsa7 = self.prefix.endswith(".layers.7.self_attn.o_proj")
        if trace_qsa7:
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_qsa_operands, observe_target_layer

            observe_target_layer("qsa7.out_local", output_parallel)
            if bias_ is None and self.bias is None:
                capture_qsa_operands(7, input_parallel, self.weight, output_parallel, kind="out")
"""),
            (post, post + """        if trace_qsa7:
            observe_target_layer("qsa7.out_reduced", output)
"""),
        ]
    for old, new in edits:
        if source.count(old) != 1:
            raise ValueError("unexpected layer-7 verifier anchor")
        source = source.replace(old, new)
    ast.parse(source)
    return source


def stage_layer11(raw, component):
    digests = {
        "decoder": "b1daed86fadd84d5270d51b79a9ec9658683bbddb0e5775619d8d4967380b5c6",
        "qsa": "8506c61f0e34e359ef34b907bc8a9c7cb89c1592f86c6467ff305a8db547545c",
        "out-reference": "6cd74d155a21775334c33c8b537c570cd90949cd7e52d1e09f4991b9361e5819",
        "q-gate-reference": "d7d2bb57bdc20b202ab5ef6ce0acbdc3c3a2b4e0006aa71731514f25606e58f8",
        "linear": "cf25dca5314b99d27685ad0b456889b902031f2703fa1a8a8837eaa531ae5c3c",
    }
    if hashlib.sha256(raw).hexdigest() != digests[component]:
        raise ValueError("unexpected layer-11 verifier source")
    source = raw.decode()
    if component == "out-reference":
        anchor = '                capture_qsa_operands(11, input_parallel, self.weight, output_parallel, kind="out")\n'
        hook = """                from vllm.v1.worker.gpu.radiance_grouped_observer import replay_qsa_output_reference

                output_parallel = replay_qsa_output_reference(11, input_parallel, output_parallel)
"""
        if source.count(anchor) != 1:
            raise ValueError("unexpected layer-11 output replay anchor")
        source = source.replace(anchor, anchor + hook)
        ast.parse(source)
        return source
    if component == "q-gate-reference":
        anchor = '        observe_qsa("effective-qkv", qkv)\n'
        hook = """        if ".layers.11." in self.layer_name:
            from vllm.v1.worker.gpu.radiance_grouped_observer import replay_qsa11_q_gate_reference

            qkv = replay_qsa11_q_gate_reference(hidden_states, qkv)
"""
        if source.count(anchor) != 1:
            raise ValueError("unexpected effective QSA QKV anchor")
        source = source.replace(anchor, hook + anchor)
        ast.parse(source)
        return source
    if component == "decoder":
        snippets = [
            f'        if self.layer_idx == 10:\n            observe_target_layer("layer10.{site}", {value})\n'
            for site, value in (("input", "hidden_states"), ("attention_input", "block_input"),
                                ("attention_result", "attn_out"), ("mlp_input", "block_input"),
                                ("mlp_result", "mlp_out"))
        ]
        replacements = [(old, old.replace("== 10", "== 11").replace("layer10.", "layer11."))
                        for old in snippets]
    else:
        if component == "qsa":
            spans = (
                ('        if ".layers.7." in self.layer_name:', '\n        if ".layers.31."'),
                ('            if ".layers.7." in self.layer_name:', '\n\n\n            if ".layers.31."'),
                ('        if ".layers.7." in self.layer_name and self.qkv_proj.bias is None:',
                 '\n        if ".layers.3."'),
            )
        else:
            spans = (
                ('        trace_qsa7 = ', '\n        trace_gdn'),
                ('        if trace_qsa7:\n            observe_target_layer("qsa7.out_reduced", output)',
                 '\n        if trace_'),
            )
        replacements = []
        for start, end in spans:
            begin = source.index(start)
            block = source[begin:source.index(end, begin)]
            patched = (block.replace(".layers.7.", ".layers.11.").replace("qsa7", "qsa11")
                       .replace("capture_qsa_operands(7,", "capture_qsa_operands(11,"))
            replacements.append((block, "\n" + patched))
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError("unexpected layer-11 verifier anchor")
        source = source.replace(old, old + new)
    ast.parse(source)
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--boundary-only", action="store_true")
    parser.add_argument("--grouped-verifier", action="store_true")
    parser.add_argument("--grouped-substitution", action="store_true")
    parser.add_argument("--checkpoint53-projection", choices=("qkv", "out", "out-reference"))
    parser.add_argument("--layer7-probe", choices=("decoder", "qsa", "linear"))
    parser.add_argument("--layer11-probe", choices=("decoder", "qsa", "linear", "q-gate-reference", "out-reference"))
    args = parser.parse_args()
    if args.layer11_probe:
        staged = stage_layer11(args.source.read_bytes(), args.layer11_probe)
        with args.output.open("x") as stream:
            stream.write(staged)
        raise SystemExit(0)
    raw = args.source.read_bytes()
    if args.layer7_probe:
        with args.output.open("x") as stream:
            stream.write(stage_layer7(raw, args.layer7_probe))
        raise SystemExit(0)
    if args.checkpoint53_projection:
        kind = args.checkpoint53_projection.removesuffix("-reference")
        digests = {
            "qkv": "8634ca60f04cab87719912354b6e96c15aeafbd63a13a09054326e92b2068d87",
            "out": "392baa476b35208f6ece2ef1cdf6e54223aa13627776508773505b881d76b7d1",
        }
        if hashlib.sha256(raw).hexdigest() != digests[kind]:
            parser.error("unexpected QSA verifier projection source")
        if kind == "qkv":
            anchor = '        observe_qsa("raw-qkv", qkv)\n'
            hook = """        if ".layers.3." in self.layer_name and self.qkv_proj.bias is None:
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_qsa3_operands

            capture_qsa3_operands(hidden_states, self.qkv_proj.weight, qkv, kind="qkv")
"""
        else:
            anchor = '            observe_target_layer("qsa.out_local", output_parallel)\n'
            hook = """            if bias_ is None and self.bias is None:
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_qsa3_operands

                capture_qsa3_operands(input_parallel, self.weight, output_parallel, kind="out")
"""
        if args.checkpoint53_projection == "out-reference":
            hook = """            if bias_ is None and self.bias is None:
                from vllm.v1.worker.gpu.radiance_grouped_observer import replay_qsa3_output_reference

                output_parallel = replay_qsa3_output_reference(input_parallel, output_parallel)
"""
        source = raw.decode()
        if source.count(anchor) != 1:
            raise ValueError("unexpected QSA verifier capture anchor")
        result = source.replace(anchor, anchor + hook)
        ast.parse(result)
        with args.output.open("x") as stream:
            stream.write(result)
        raise SystemExit(0)
    if args.grouped_verifier and hashlib.sha256(raw).hexdigest() != (
        "d035b321ae01586d999b4e65b265560bf90d0c2c019383badc69385638ead928"
    ):
        raise SystemExit("unexpected grouped verifier QSA source")
    with args.output.open("x") as stream:
        stream.write(instrument(raw.decode(), boundary_only=args.boundary_only,
                                grouped_verifier=args.grouped_verifier,
                                grouped_substitution=args.grouped_substitution))
