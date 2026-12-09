"""Apply the verified R4D pair to pinned GDN layer descriptors on one marked step."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

CONFIG_SHA256 = "74227dd615bf1ea975aa676bdf355a0379858c12f394b5365cd9dfa5fc2c70bc"


def stage(source, config):
    if sha256(config).hexdigest() != CONFIG_SHA256:
        raise ValueError("candidate must use the verified Qwen3.8 checkpoint config")
    data = json.loads(config)["text_config"]
    layers = tuple(i for i, kind in enumerate(data["layer_types"]) if kind == "linear_attention")
    if len(layers) != 48 or layers[:3] != (0, 1, 2):
        raise ValueError("unexpected Qwen3.8 GDN inventory")
    a = '        frame = conv_active(self.prefix)\n        if frame is not None and frame["positions"] in ([14], [26]):\n'
    b = '        if frame is not None and frame["states"].get("single_row_r4d_applied"):\n'
    c = '            frame["states"]["single_row_r4d_recurrence_applied"] = True\n'
    for anchor in (a, b, c):
        if source.count(anchor) != 1:
            raise ValueError("combined candidate source drift")
    source = source.replace(a, f'''        from ie026_gdn_boundary import ACTIVE

        frame = ACTIVE.get()
        parts = self.prefix.split(".")
        layer = int(parts[-2]) if len(parts) >= 3 and parts[-3] == "layers" and parts[-2].isdigit() else None
        apply_pair = frame is not None and frame["positions"] == [14] and layer in {layers!r}
        if apply_pair:
''')
    source = source.replace(b, "        if apply_pair:\n")
    return source.replace(c, c+'''            frame["states"].setdefault("r4d_family_layers", []).append(layer)
''')


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("config", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    result = stage(a.source.read_text(), a.config.read_bytes())
    compile(result, str(a.source), "exec")
    with a.output.open("x") as out:
        out.write(result)
