#!/usr/bin/env python3
"""Stage the synchronized state-index observer on top of the A11 host hook."""

import argparse
from pathlib import Path

from stage_grouped_verifier_observer import stage

ANCHOR = """            self.model_state.preprocess_state(
                input_batch,
                block_tables,
                self.kv_cache_config,
                self.req_states.num_computed_tokens.gpu,
            )
"""
HOOK = """            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_state
            observe_state(
                self.model_state,
                input_batch,
                scheduler_output.scheduled_spec_decode_tokens,
                batch_desc.cg_mode.name,
                self.adaptive_verification is not None,
                self.block_tables,
            )
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    text = stage(args.source.read_bytes())
    if text.count(ANCHOR) != 1:
        raise ValueError("state pre-copy observation anchor moved")
    text = text.replace(ANCHOR, ANCHOR + HOOK)
    compile(text, str(args.output), "exec")
    with args.output.open("x") as out:
        out.write(text)


if __name__ == "__main__":
    main()
