"""Reuse focal GDN and projection observers at one subsequent layer."""
from pathlib import Path
import sys

from install_layer5 import replace


def install(root, layer):
    if not 0 <= layer < 64 or layer == 5:
        raise ValueError("invalid follow-on layer")
    marker = f".layers.{layer}."
    gdn = root / "qwen_gdn_linear_attn.py"
    source = gdn.read_text()
    marker_component = '            component(stage, value, indices)\n'
    source = replace(source, marker_component, marker_component + f'''        if "{marker}" in self.prefix:
            from focal_gdn import component
            component("followon-" + stage, value, indices)
''')
    anchor = '            entry(self, attn_metadata, qkvz, ba)\n'
    source = replace(source, anchor, anchor + f'''        if "{marker}" in self.prefix:
            from followon_gdn import entry
            entry(self, attn_metadata, qkvz, ba)
''')
    compile(source, str(gdn), "exec")
    gdn.write_text(source)
    path = root / "linear.py"
    source = path.read_text()
    left, scoped = source.split("class RowParallelLinear(", 1)
    anchor = '            record(self, "projection-local", output_parallel)\n'
    scoped = replace(scoped, anchor, anchor + f'''        if "{marker}" in self.prefix and self.prefix.endswith(".out_proj"):
            from focal_gdn import component
            component("followon-projection-input", input_parallel, None)
            component("followon-projection-local", output_parallel, None)
''')
    anchor = '            record(self, "projection-return", output)\n'
    scoped = replace(scoped, anchor, anchor + f'''        if "{marker}" in self.prefix and self.prefix.endswith(".out_proj"):
            component("followon-projection-return", output, None)
''')
    source = left + "class RowParallelLinear(" + scoped
    compile(source, str(path), "exec")
    path.write_text(source)


if __name__ == "__main__":
    install(Path(sys.argv[1]), int(sys.argv[2]))
