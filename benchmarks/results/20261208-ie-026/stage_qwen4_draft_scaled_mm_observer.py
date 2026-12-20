"""Stage dispatch observation in the pinned ROCm FP8 scaled-MM wrapper."""

import argparse
from hashlib import sha256
from pathlib import Path

SOURCE_SHA256 = "9465a0af777a946f9a0a4897dfb076469b7a85ba5af6d1ff70618e9280629ad3"


def stage(source):
    if sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError("installed ROCm scaled-MM source changed")
    text = source.decode()
    for anchor, name in (("        output = ops.wvSplitKQ(\n", "wvSplitKQ"),
                         ("        output = torch._scaled_mm(\n", "torch._scaled_mm")):
        if text.count(anchor) != 1:
            raise ValueError(f"ROCm scaled-MM branch moved at {name}")
        hook = ("        from vllm.v1.worker.gpu.radiance_grouped_observer import observe_draft_scaled_mm\n"
                f'        observe_draft_scaled_mm(A, B, As, Bs, "{name}")\n')
        text = text.replace(anchor, hook + anchor)
    anchor = "    return output\n"
    if text.count(anchor) != 1:
        raise ValueError("ROCm scaled-MM return anchor moved")
    hook = """    from vllm.v1.worker.gpu.radiance_grouped_observer import replay_draft_scaled_mm
    replay_draft_scaled_mm(A, B, As, Bs, bias, out_dtype, output, ops, num_compute_units)
"""
    return text.replace(anchor, hook + anchor)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    patched = stage(args.source.read_bytes())
    compile(patched, str(args.output), "exec")
    with args.output.open("x") as stream:
        stream.write(patched)
