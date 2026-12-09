"""Stage Flash-Next path receipts against the archived V2 worker source."""
import argparse
from hashlib import sha256
from pathlib import Path

WORKER_SHA256 = "4adb8af328a711e9ffd350f5edf5bc597506bbdc5a8990215ec2af6e4b0a6f34"


def stage(source):
    if sha256(source.encode()).hexdigest() != WORKER_SHA256:
        raise ValueError("Flash-Next V2 worker source fingerprint changed")
    before = "        # Run model.\n"
    after = "        self.kv_connector.finish_forward()\n"
    if source.count(before) != 1 or source.count(after) != 1:
        raise ValueError("Flash-Next forward seam changed")
    enter = """        from flashnext_host_dispatch_trace import note_path
        note_path("entered", batch_desc.cg_mode.name, input_batch.num_tokens,
                  input_batch.num_tokens_after_padding, ubatch_state is not None)
"""
    leave = """        note_path("returned", batch_desc.cg_mode.name, input_batch.num_tokens,
                  input_batch.num_tokens_after_padding, ubatch_state is not None)
"""
    return source.replace(before, before + enter).replace(after, leave + after)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    edited = stage(args.source.read_text())
    compile(edited, str(args.output), "exec")
    with args.output.open("x") as output:
        output.write(edited)
