#!/usr/bin/env python3
"""Stage a opt-in observation hooks for the exact A11 AMD stock runner."""

import argparse
import hashlib
from pathlib import Path

RUNNER_SHA256 = "b5bde6b2a7f3db9bc9be6b8406907bd5c95d092d9a585c62cdb61c58fcf15a57"
ANCHOR = "            block_tables, slot_mappings = self.prepare_attn(input_batch)\n"
HOOK = """            from vllm.v1.worker.gpu.radiance_grouped_observer import observe, observe_packet, observe_prefill
            observe_prefill(input_batch, batch_desc.cg_mode.name)
            observe(
                input_batch,
                scheduler_output.scheduled_spec_decode_tokens,
                batch_desc.cg_mode.name,
                self.adaptive_verification is not None,
            )
            observe_packet(
                input_batch,
                scheduler_output.scheduled_spec_decode_tokens,
                batch_desc.cg_mode.name,
                self.adaptive_verification is not None,
                slot_mappings,
            )
"""


def stage(source):
    if hashlib.sha256(source).hexdigest() != RUNNER_SHA256:
        raise ValueError("installed runner source digest changed")
    text = source.decode()
    if text.count(ANCHOR) != 1:
        raise ValueError("runner observation anchor moved")
    return text.replace(ANCHOR, ANCHOR + HOOK)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    text = stage(args.source.read_bytes())
    compile(text, str(args.output), "exec")
    with args.output.open("x") as f:
        f.write(text)


if __name__ == "__main__":
    main()
