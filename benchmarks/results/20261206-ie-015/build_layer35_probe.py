"""Instrument layer 35's HC and QSA boundaries for the known producer row."""
from pathlib import Path
import sys

from build_deferred_probe import insert


HELPER = '''
def _ie015_qsa_boundary(layer, stage, value):
    if ".layers.35." in layer.layer_name:
        capture = getattr(get_forward_context(), "ie015_capture", None)
        if capture is not None:
            arena, request, row, geometry = capture
            arena.record(request, "qsa35:" + stage, value[row].detach().contiguous(),
                         row=row, geometry=geometry)


'''


def main(root):
    model = root / "model.py"
    source = model.read_text()
    old = '((stage == "input" and 0 <= layer.layer_idx <= 36) or (layer.layer_idx == 36 and stage == "attention-input"))'
    if source.count(old) != 1:
        raise ValueError("unexpected existing owner trace")
    source = source.replace(old, "layer.layer_idx in (34, 35, 36)")
    offset = source.index('        _phase2_width_layer_capture(self, "input"')
    head, tail = source[:offset], source[offset:]
    for anchor in ('if self.layer_idx in (1, 2):', 'if self.layer_idx == 2 and block_input.shape'):
        tail = tail.replace(anchor, anchor.replace("(1, 2)", "(1, 2, 35)").replace("== 2 and", "in (2, 35) and"))
    compile(head + tail, str(model), "exec")
    model.write_text(head + tail)
    qsa = root / "qsa.py"
    insert(qsa, "def qwen4_exp_qsa_with_output(\n", HELPER, before=True)
    insert(qsa, "        encoded_layer_name = _encode_layer_name(self.layer_name)\n",
           '        _ie015_qsa_boundary(self, "qkv", qkv)\n')
    anchor = '        if selected.shape != (\n'
    insert(qsa, anchor, '        _ie015_qsa_boundary(self, "selected", selected)\n', before=True)
    insert(qsa, '        assert query is not None\n',
           '        _ie015_qsa_boundary(self, "query", query)\n')
    source = qsa.read_text()
    target = ('output, _ = _natural_qsa_m1_projection(self.layer_name, self.o_proj, flat_output)'
              if '_natural_qsa_m1_projection(self.layer_name, self.o_proj, flat_output)' in source
              else 'output, _ = self.o_proj(flat_output)')
    if source.count(target) != 2:
        raise ValueError("unexpected QSA output routes")
    for indent in (12, 8):
        anchor = f'\n{" " * indent}{target}\n'
        patches = [
            f'_ie015_qsa_boundary(self, "sparse-output", attn_output)',
            f'_ie015_qsa_boundary(self, "projection-input", flat_output)',
            target,
        ]
        source = source.replace(anchor, "\n" + "".join(" " * indent + line + "\n" for line in patches), 1)
    compile(source, str(qsa), "exec")
    qsa.write_text(source)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
