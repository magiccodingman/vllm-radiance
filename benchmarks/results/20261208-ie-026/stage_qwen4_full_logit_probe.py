"""Stage the existing private logit probe on the exact FULL-decode derivative."""
import argparse
from hashlib import sha256
from pathlib import Path

RUNNER_SHA256 = "b5bde6b2a7f3db9bc9be6b8406907bd5c95d092d9a585c62cdb61c58fcf15a57"


def stage(runner, probe):
    if sha256(runner.encode()).hexdigest() != RUNNER_SHA256:
        raise ValueError("FULL-decode derivative runner changed")
    runner_anchor = "        if self.masked_token_ids is not None:"
    probe_anchor = '    arrays = {"head": hidden[0]}'
    if runner.count(runner_anchor) != 1 or probe.count(probe_anchor) != 1:
        raise ValueError("Private logit probe staging anchors changed")
    probe_call = """        from ie026_qwen4_prefill_logit_probe import capture as capture_prefill_scores

        capture_prefill_scores(input_batch, logits, sample_hidden_states, shard_metadata is not None)
"""
    guard = '    if not (root / "probe.enabled").is_file():\n        return\n'
    return (runner.replace(runner_anchor, probe_call + runner_anchor),
            probe.replace(probe_anchor, guard + probe_anchor))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for name, source in zip(("model_runner.py", "ie026_qwen4_prefill_logit_probe.py"),
                            stage(args.runner.read_text(), args.probe.read_text()), strict=True):
        compile(source, name, "exec")
        with (args.output / name).open("x") as out:
            out.write(source)
