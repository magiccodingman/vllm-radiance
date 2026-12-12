"""Add passive GDN observers to compatible held-out sites without extending the repair."""

import argparse
from hashlib import sha256
from pathlib import Path

from stage_qwen38_holdout_recurrent import replace

PINS = {
    "ie026_native_layers.py": "13d95b57526256cc8d9dc32845b8e6678f0017b2f9b5c459acf5cccaa881dc8a",
    "ie026_gdn_boundary.py": "114f17270a3019a74190eba032402723843a75804c49e46d359925f70a1d6142",
    "qwen_gdn_linear_attn.py": "1bc7131467c3e5749d27b30256090bb302ad55787b1df7b9bb2107f6a3ee06e4",
}

LAYERS = (1, 2, 4, 5)


def stage(target):
    sources = {}
    for name, pin in PINS.items():
        path = target / name
        if sha256(path.read_bytes()).hexdigest() != pin:
            raise ValueError(f"observer source drift: {name}")
        sources[name] = path.read_text()

    name = "ie026_gdn_boundary.py"
    text = replace(sources[name], '''    if frame is None or ".layers.0." not in "."+prefix:
        return None
    return frame
''', '''    if frame is None:
        return None
    for layer, owned in frame["owned_layers"].items():
        if f".layers.{layer}." in "." + prefix:
            return owned
    return None
''')
    sources[name] = replace(text, '/ie026-capture/gdn0-rank{rank}.jsonl',
                            '/ie026-capture/gdn{frame[\'layer\']}-rank{rank}.jsonl')

    name = "ie026_native_layers.py"
    text = replace(sources[name], '''    frame=dict(indices=indices,positions=[pos for _,pos in targets],rows={},states={})
    handle=ACTIVE.set(frame)
''', f'''    observed_layers = (0, *{LAYERS!r}) if step == 1 else (0,)
    owned_layers = {{
        layer: dict(layer=layer, indices=indices, positions=[pos for _, pos in targets],
                    rows={{}}, states={{}})
        for layer in observed_layers
    }}
    handle=ACTIVE.set(dict(owned_layers=owned_layers))
''')
    sources[name] = replace(text, "    emit(frame,torch.distributed.get_rank(),step)\n",
                            "    for frame in owned_layers.values():\n"
                            "        emit(frame,torch.distributed.get_rank(),step)\n")

    name = "qwen_gdn_linear_attn.py"
    sources[name] = replace(sources[name], '        if frame is not None and frame["positions"] == [12]:\n',
                            '        if frame is not None and frame["layer"] == 0 and frame["positions"] == [12]:\n')
    for name, text in sources.items():
        compile(text, name, "exec")
    for name, text in sources.items():
        (target / name).write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    stage(parser.parse_args().target)
