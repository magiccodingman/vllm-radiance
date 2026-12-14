"""Stage pre-insert context K/V observation on the pinned DFlash model."""

import argparse
from hashlib import sha256
from pathlib import Path

SOURCE_SHA256 = "5e92a4f146db162db107bcf3c3cbb2834b06b32f139f55260fd7949e614537df"
ANCHOR = "        all_k_final = all_k_normed.view(L, num_ctx, nkv, hd)\n"
HOOK = """        from vllm.v1.worker.gpu.radiance_grouped_observer import observe_draft_context
        observe_draft_context(context_positions, all_k_final, all_v, context_slot_mapping)
"""


def stage(source):
    if sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError("installed DFlash context model source changed")
    text = source.decode()
    if text.count(ANCHOR) != 1:
        raise ValueError("DFlash context insertion anchor moved")
    return text.replace(ANCHOR, ANCHOR + HOOK)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    patched = stage(args.source.read_bytes())
    compile(patched, str(args.output), "exec")
    with args.output.open("x") as stream:
        stream.write(patched)
