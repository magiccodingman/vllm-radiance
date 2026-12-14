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


FEATURE_ANCHOR = """            if self.pcp_manager is not None:
                self.pcp_manager.sync_drafts(
                    draft_tokens, input_batch.idx_mapping, self.speculator.draft_logits
                )
"""
QUERY_ANCHOR = "            with self.draft_context():\n                draft_tokens = self.speculator.propose(\n"
QUERY_HOOK = """            from vllm.v1.worker.gpu.radiance_grouped_observer import select_draft_query_rows
            select_draft_query_rows(input_batch)
"""
FEATURE_HOOK = """            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_draft_features
            observe_draft_features(input_batch, self.speculator, aux_hidden_states, draft_tokens)
"""


SAMPLE_ANCHOR = """            sampler_output = self.rejection_sampler(
                logits,
                input_batch,
                # Draft logits are needed for probabilistic rejection sampling.
                self.speculator.draft_logits,
            )
"""
SAMPLE_BEFORE = """            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_verifier
            observe_target_verifier(
                input_batch, hidden=sample_hidden_states, logits=logits,
                draft_logits=self.speculator.draft_logits,
            )
"""
SAMPLE_AFTER = "            observe_target_verifier(input_batch, sampler=sampler_output)\n"


def stage(source):
    if hashlib.sha256(source).hexdigest() != RUNNER_SHA256:
        raise ValueError("installed runner source digest changed")
    text = source.decode()
    if text.count(ANCHOR) != 1:
        raise ValueError("runner observation anchor moved")
    if text.count(FEATURE_ANCHOR) != 1 or text.count(QUERY_ANCHOR) != 1:
        raise ValueError("drafter feature observation anchor moved")
    if text.count(SAMPLE_ANCHOR) != 1:
        raise ValueError("target rejection observation anchor moved")
    return (text.replace(ANCHOR, ANCHOR + HOOK)
            .replace(SAMPLE_ANCHOR, SAMPLE_BEFORE + SAMPLE_ANCHOR + SAMPLE_AFTER)
            .replace(FEATURE_ANCHOR, FEATURE_HOOK + FEATURE_ANCHOR)
            .replace(QUERY_ANCHOR, QUERY_HOOK + QUERY_ANCHOR))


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
