"""Instrument the layer-5 rank-local unquantized projection for IE-019."""
from pathlib import Path
import sys

from install_layer5 import replace


def install(path, module="gdn_stock_screen"):
    if module not in ("gdn_stock_screen", "gdn_live_dispatch", "wmma_stock_screen", "wmma_focal"):
        raise ValueError("invalid GDN observer module")
    source = path.read_text()
    left, scoped = source.split("class RowParallelLinear(", 1)
    anchor = "        output_parallel = apply_flattened(apply, input_parallel)\n"
    scoped = replace(scoped, anchor, f'''        if ".layers.5." in self.prefix and self.prefix.endswith(".out_proj"):
            from {module} import observe
            output_parallel = observe(self, input_parallel, bias_, apply)
        else:
            output_parallel = apply_flattened(apply, input_parallel)
''')
    changed = left + "class RowParallelLinear(" + scoped
    compile(changed, str(path), "exec")
    path.write_text(changed)


if __name__ == "__main__":
    install(Path(sys.argv[1]), *sys.argv[2:])
