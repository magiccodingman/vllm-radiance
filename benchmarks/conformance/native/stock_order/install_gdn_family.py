"""Instrument the installed row-parallel call without changing other operators."""
from pathlib import Path
import sys

from install_layer5 import replace


def install(path):
    source = path.read_text()
    anchor = '''        if ".layers.5." in self.prefix and self.prefix.endswith(".out_proj"):
            from wmma_focal import observe
            output_parallel = observe(self, input_parallel, bias_, apply)
        else:
            output_parallel = apply_flattened(apply, input_parallel)
'''
    source = replace(source, anchor, '''        if self.prefix.endswith(".linear_attn.out_proj"):
            from gdn_family_probe import observe
            output_parallel = observe(self, input_parallel, bias_, apply)
        else:
            output_parallel = apply_flattened(apply, input_parallel)
''')
    compile(source, str(path), "exec")
    path.write_text(source)


if __name__ == "__main__":
    install(Path(sys.argv[1]))
