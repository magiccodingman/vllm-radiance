"""Feed a pinned Efficient RAD2 directory to the upstream recording builder, host only."""
import hashlib
import json
import struct
import sys
from pathlib import Path

from prepare import QAD

sys.path.insert(0, str(QAD))
from compose import Rad
from fixture import write_pair

EXPECTED = "cd7bce5059afd03d7690bc0bee94a098998c25f46a7ece3a32fcc31c16fa0f70"


def project(path, out):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != EXPECTED:
            raise ValueError("expected mix-efficient-df.rad")
    model = Rad(path)
    out.mkdir()
    params = {k: int(model.meta["text_config." + k][1]) for k in (
        "hidden_size", "num_attention_heads", "num_key_value_heads",
        "num_hidden_layers", "vocab_size", "head_dim")}
    write_pair(params, out / "cards")
    with (out / "directory.inc").open("x") as f:
        print("static_assert(sizeof(RadEncoding) == 568);", file=f)
        for key, (kind, value) in model.meta.items():
            if not key.startswith(("text_config.", "draft.")) and key not in (
                "layer_types", "layer_rope_theta", "sliding_window", "qk_scale_factor",
                "final_logit_softcapping", "output_multiplier", "rope_theta"):
                continue
            if kind == 100:
                value, = struct.unpack("<d", struct.pack("<Q", value))
            print(f"mk.set({json.dumps(key)}, {json.dumps(str(value))});", file=f)
        used = set()
        # Recording builder matches substrings. Install longest names first.
        for name in sorted(model.items, key=len, reverse=True):
            row = model.items[name]
            index = row[3]
            if index not in used:
                raw = ",".join(map(str, model.enc(row)))
                print(f"static const unsigned char e{index}[] = {{{raw}}};", file=f)
                used.add(index)
            dims = ",".join(map(str, row[5:5+row[4]]))
            key = json.dumps(name)
            print(f"add({key}, e{index}, {{{dims}}});", file=f)


if __name__ == "__main__":
    project(Path(sys.argv[1]), Path(sys.argv[2]))
