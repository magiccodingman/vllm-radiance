"""Attach existing decoder boundary taps to the exact packaged model source."""

import argparse
from hashlib import sha256
from pathlib import Path

MODEL_SHA = "2264a838a1de886f85e9887398d032814a3ee140dc3d9c9faae00dc3f47a8a02"


def patch(payload):
    if sha256(payload).hexdigest() != MODEL_SHA:
        raise ValueError("grouped held-out model source drift")
    source = payload.decode()
    start = source.index("        attn_hc = self.attn_hyper_connection\n")
    end = source.index("\n\nclass Qwen4ExpMixtureOfExperts", start)
    decoder = source[start:end]
    for anchor, indent, stage, value in (
        ("        attn_hc = self.attn_hyper_connection\n", 8, "entry", "hidden_states"),
        ("        if aux_taps is not None:\n", 8, "attention-input", "block_input"),
        ("        mlp_hc = self.mlp_hyper_connection\n", 8, "attention-output", "attn_out"),
        ("        if self.use_sequence_parallel:\n", 8, "mlp-input", "block_input"),
        ("        return hidden_states, mlp_out, injection\n", 8, "mlp-output", "mlp_out"),
    ):
        if decoder.count(anchor) != 1:
            raise ValueError(f"missing or ambiguous {stage} tap")
        call = (" " * indent + f'observe(self.layer_idx, "{stage}", {value}, '
                'positions, self.use_hc_sequence_parallel)\n')
        decoder = decoder.replace(anchor, call + anchor, 1)
    decoder = ("        from ie026_qwen4_prefill_boundary import observe_grouped_heldout as observe\n\n"
               + decoder)
    result = source[:start] + decoder + source[end:]
    compile(result, "model.py", "exec")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x") as file:
        file.write(patch(args.source.read_bytes()))
