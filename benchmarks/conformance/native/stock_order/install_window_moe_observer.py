"""Add the existing MoE observer at one authenticated replay position."""
from pathlib import Path
import sys
from install_layer5 import replace
from install_moe_boundary_probe import install


def configure(root, layer, position):
    install(root / "model.py", layer)
    helper = root / "moe_boundary_probe.py"
    source = helper.read_text()
    source = replace(source, "    if coord is None:", f"""    from expanded_window import position
    if coord is None or position() != {position}:""")
    compile(source, str(helper), "exec")
    helper.write_text(source)


if __name__ == "__main__":
    configure(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
