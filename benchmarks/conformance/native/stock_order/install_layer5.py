"""Install a passive layer-5 GDN observer into a staged focal replay."""
from pathlib import Path
import sys


def replace(source, old, new, expected=1):
    if source.count(old) != expected:
        raise ValueError(f"ambiguous layer-5 anchor: {old}")
    return source.replace(old, new)


def install(root):
    path = root / "qwen_gdn_linear_attn.py"
    source = path.read_text()
    source = replace(source, 'if ".layers.2." in self.prefix:\n            from focal_gdn import',
                     'if ".layers.5." in self.prefix:\n            from focal_gdn import', 2)
    compile(source, str(path), "exec")
    path.write_text(source)


def install_projection(path):
    source = path.read_text()
    before = "        output_parallel = apply_flattened(apply, input_parallel)\n"
    after = "        if not self.return_bias:\n            return output"
    left, scoped = source.split("class RowParallelLinear(", 1)
    scoped = replace(scoped, before, before + '''        if ".layers.5." in self.prefix and self.prefix.endswith(".out_proj"):
            from layer5_projection import record
            record(self, "projection-input", input_parallel)
            record(self, "projection-local", output_parallel)
''')
    scoped = replace(scoped, after, '''        if ".layers.5." in self.prefix and self.prefix.endswith(".out_proj"):
            record(self, "projection-return", output)
''' + after)
    source = left + "class RowParallelLinear(" + scoped
    compile(source, str(path), "exec")
    path.write_text(source)


if __name__ == "__main__":
    install(Path(sys.argv[1]))
    if len(sys.argv) == 3:
        install_projection(Path(sys.argv[2]))
