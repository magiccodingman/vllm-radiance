"""Stage a bounded observer at the first non-GDN boundary."""
from pathlib import Path
import sys

from install_layer5 import replace


def install(path, layer):
    source = path.read_text()
    anchor = "        self.n_shared_experts = int(config.shared_expert_intermediate_size > 0)\n"
    scoped = f'".layers.{layer}." in prefix'
    source = replace(source, anchor, anchor + f'''        if {scoped}:
            from moe_boundary_probe import hooks
            hooks(self)
''')
    anchor = "                return gate._return(result)\n"
    source = replace(source, anchor, f'''                if {scoped}:
                    from moe_boundary_probe import trace
                    trace("router-input", x)
                    trace("router-logits", result)
''' + anchor)
    source = replace(source, "self.layer_idx in (2, 35) and block_input.shape[0]",
                     f"self.layer_idx in (2, {layer}, 35) and block_input.shape[0]", 2)
    compile(source, str(path), "exec")
    path.write_text(source)


if __name__ == "__main__":
    install(Path(sys.argv[1]), int(sys.argv[2]))
