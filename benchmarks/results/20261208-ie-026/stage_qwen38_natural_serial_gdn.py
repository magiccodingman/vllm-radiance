"""Reuse the qualified descriptor guard for an isolated natural serial GDN arm."""

import argparse
from hashlib import sha256
from pathlib import Path

from stage_qwen38_holdout_recurrent import replace
from stage_qwen38_shared_serial import REFERENCE, between, pinned

INSTALLED = "d7cf8560836aaa27ff7e652eedeb18c15f5f48bdf80af5f0ca6824af174ab30d"


def stage(raw, reference):
    if sha256(raw).hexdigest() != INSTALLED:
        raise ValueError("pinned image GDN source drift")
    source = raw.decode()
    reference = pinned(reference, REFERENCE)
    decode = "    if have_spec and not have_prefill and md.num_decodes == 0:"
    admission = between(reference, "    if (SERIAL_VERIFY and PATHS", decode)
    source = replace(source, decode, admission + decode)
    forward = "def forward_core_fused("
    guard = between(reference, "def _serial_verify_slot(", forward)
    source = replace(source, forward, guard + forward)
    spec = "    # ---- speculative decode: every token is a candidate of a spec sequence"
    execution = between(reference, '    if kind == "serial-verify":', spec)
    source = replace(source, spec, execution + spec)
    enabled = next(line for line in reference.splitlines() if line.startswith("SERIAL_VERIFY = "))
    anchor = next(line for line in source.splitlines() if line.startswith("PATHS = "))
    source = replace(source, anchor + "\n", anchor + "\n" + enabled + "\n")
    compile(source, "<pinned natural serial GDN arm>", "exec")
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    print(stage(args.source.read_bytes(), args.reference), end="")
