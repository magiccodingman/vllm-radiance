"""Stage read-only QSA boundary observations against the installed source."""
import argparse
import ast
from pathlib import Path


def instrument(source, *, boundary_only=False):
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
    capture = '''        observe_qsa("raw-qkv", qkv)
        if ".layers.3." in self.layer_name:
            from ie026_qwen4_prefill_boundary import intervene_layer3_qkv, retain_layer3_qsa_replay
            retain_layer3_qsa_replay(hidden_states, qkv, self.qkv_proj.weight, positions)
            intervene_layer3_qkv(hidden_states, qkv, self.qkv_proj.weight, positions)
'''
    if boundary_only:
        capture = '        observe_qsa("raw-qkv", qkv)\n'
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
    ast.parse(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--boundary-only", action="store_true")
    args = parser.parse_args()
    with args.output.open("x") as stream:
        stream.write(instrument(args.source.read_text(), boundary_only=args.boundary_only))
