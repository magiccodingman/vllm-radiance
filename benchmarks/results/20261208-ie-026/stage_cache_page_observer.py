"""Stage eager-only cache page observations on the exact qualified worker."""

import argparse
import hashlib
from pathlib import Path

WORKER_SHA = "b5bde6b2a7f3db9bc9be6b8406907bd5c95d092d9a585c62cdb61c58fcf15a57"
ANCHOR = "                        model_output = self.model(**model_inputs)\n"
TAP = """                        if not dummy_run:
                            from vllm.v1.worker.gpu.radiance_cache_page_observer import observe
                            observe(self, input_batch, block_tables, attn_metadata, scheduler_output, "{phase}")
"""


def stage(source):
    if hashlib.sha256(source).hexdigest() != WORKER_SHA:
        raise ValueError("Cache observation worker fingerprint changed")
    text = source.decode()
    if text.count(ANCHOR) != 1:
        raise ValueError("Expected one eager forward anchor")
    updated = text.replace(ANCHOR, TAP.format(phase="before") + ANCHOR + TAP.format(phase="after"))
    compile(updated, "model_runner.py", "exec")
    return updated


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x") as output:
        output.write(stage(args.source.read_bytes()))
