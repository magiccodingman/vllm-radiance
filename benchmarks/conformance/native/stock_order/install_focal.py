"""Gate the HC family at one marked forward and sample its GDN predecessor."""
from pathlib import Path
import sys


def change(path, old, new):
    source = path.read_text()
    if source.count(old) != 1:
        raise ValueError(f"ambiguous focal anchor in {path}")
    source = source.replace(old, new, 1)
    compile(source, str(path), "exec")
    path.write_text(source)


root = Path(sys.argv[1])
change(root / "experimental_hc.py", "ctx.ie017_armed = ENABLE.is_file()",
       'ctx.ie017_armed = ENABLE.is_file() and getattr(ctx, "ie017_coordinate", None) is not None')
gdn = root / "qwen_gdn_linear_attn.py"
change(gdn, "    def _radiance_gdn_component(self, stage, value, indices=None):",
       '''    def _radiance_gdn_component(self, stage, value, indices=None):
        if ".layers.2." in self.prefix:
            from focal_gdn import component
            component(stage, value, indices)''')
source = gdn.read_text()
head, tail = source.split("    def _forward_core_rocm(", 1)
anchor = "        assert isinstance(attn_metadata, GDNAttentionMetadata)"
start, end = tail.split("    def _forward_core(", 1)
if start.count(anchor) != 1:
    raise ValueError("ambiguous GDN native entry")
start = start.replace(anchor, anchor + '''

        if ".layers.2." in self.prefix:
            from focal_gdn import entry
            entry(self, attn_metadata, qkvz, ba)
''', 1)
source = head + "    def _forward_core_rocm(" + start + "    def _forward_core(" + end
compile(source, str(gdn), "exec")
gdn.write_text(source)
