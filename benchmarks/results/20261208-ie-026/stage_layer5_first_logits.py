"""Apply the private layer-five first-logit observer to the pinned GPU runner."""

import argparse
from hashlib import sha256
from pathlib import Path

from stage_qwen4_full_logit_probe import RUNNER_SHA256

ANCHOR = "        if self.masked_token_ids is not None:"
CALL = """        from ie026_layer5_first_logits import capture
        capture(input_batch, logits, sample_hidden_states, shard_metadata is not None)

"""


def stage(source):
    if sha256(source).hexdigest() != RUNNER_SHA256:
        raise ValueError("layer-five private probe requires the pinned GPU runner")
    code = source.decode()
    if code.count(ANCHOR) != 1:
        raise ValueError("private logit probe staging anchor is ambiguous")
    result = code.replace(ANCHOR, CALL + ANCHOR)
    compile(result, "model_runner.py", "exec")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = stage(args.source.read_bytes())
    with args.output.open("x") as out:
        out.write(result)
