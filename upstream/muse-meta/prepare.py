"""Produce text-only model config without enabling the incompatible upstream loader."""

import json
import sys
from pathlib import Path

src, out = map(Path, sys.argv[1:])
fmt = (src / "REVISION").read_text().strip()
pins = {
    "10be8b0abc62ea899ac715f7d9ad29517b203604": "NVFP4",
    "a40eef960bfbb0afd41ced4ba1fc168f46d968bf": "INT4",
}
config = json.loads((src / "config.json").read_text())["text_config"]
config.update(
    architectures=["MuseGlimmerForCausalLM"], dtype="bfloat16", muse_format=pins[fmt]
)
out.mkdir(exist_ok=True)
(out / "config.json").write_text(json.dumps(config, indent=2))
