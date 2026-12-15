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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--boundary-only", action="store_true")
    parser.add_argument("--grouped-verifier", action="store_true")
    parser.add_argument("--grouped-substitution", action="store_true")
    parser.add_argument("--checkpoint53-projection", choices=("qkv", "out", "out-reference"))
    args = parser.parse_args()
    raw = args.source.read_bytes()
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
