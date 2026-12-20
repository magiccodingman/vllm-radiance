"""Stage a layer-zero entry observer for the pinned Qwen4 Triton GDN core."""

import argparse
from hashlib import sha256
from pathlib import Path

SOURCE_SHA256 = "29b9a8059499896afac61d805905fa3c2527ae0d786a06ec293301c94631c59d"
START = "    def _forward_core(\n"
ANCHOR = "        num_accepted_tokens = attn_metadata.num_accepted_tokens\n"
HOOK = """        from vllm.v1.worker.gpu.radiance_grouped_observer import observe_gdn_entry
        observe_gdn_entry(self, attn_metadata, conv_state, ssm_state)
"""


def stage(source):
    if sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError("installed GDN source digest changed")
    text = source.decode()
    before, core = text.split(START)
    end = core.index("\n    def ")
    body = core[:end]
    if body.count(ANCHOR) != 1:
        raise ValueError("standard Triton GDN entry anchor moved")
    return before + START + body.replace(ANCHOR, ANCHOR + HOOK) + core[end:]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    patched = stage(args.source.read_bytes())
    compile(patched, str(args.output), "exec")
    with args.output.open("x") as stream:
        stream.write(patched)
