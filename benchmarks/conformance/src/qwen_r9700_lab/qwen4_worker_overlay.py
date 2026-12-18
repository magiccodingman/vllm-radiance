"""Build the IE-004 research overlay from the exact Phase II worker source."""

import argparse
import hashlib
from pathlib import Path

from .diagnostic_contract import DiagnosticError

SOURCE = "24ef72d543ba26ed3ff52c9583e1da4cf2905e04542810bcef9be4906022f180"


STOCK_A12_SOURCE = "e685c67666f2fd5b90f7264173fbabe6be42129730b15e45b8e6a224a5c41401"


def build(source, *, trace_first_decode=False, trace_head=False, prepared_head=False):
    if hashlib.sha256(source).hexdigest() not in (SOURCE, STOCK_A12_SOURCE):
        raise DiagnosticError("worker source differs from the qualified diagnostic anchor")
    text = source.decode()
    sample_anchor = "        sampler_output: SamplerOutput | None\n"
    draft_anchor = "            if num_spec_tokens < self.num_speculative_steps:\n"
    if text.count(sample_anchor) != 1 or text.count(draft_anchor) != 1:
        raise DiagnosticError("worker injection site is ambiguous")
    text = text.replace(sample_anchor, '''        from qwen_r9700_lab.qwen4_forced_worker import (
            apply_native_history, capture_raw_logits, diagnostic_batch,
        )

        forced = diagnostic_batch(input_batch, "/ie004-history")
        if forced is not None:
            if shard_metadata is not None or grammar_output is not None or self.pp_handler is not None:
                raise RuntimeError("IE-004 requires unsharded eager greedy sampling without grammar or PP")
            rows, histories = forced
            if __import__("pathlib").Path("/ie004-evidence/raw-enabled").is_file():
                capture_raw_logits(logits, rows, histories, "/ie004-evidence/raw-logits.jsonl")
            apply_native_history(logits, rows, histories)

''' + sample_anchor)
    text = text.replace(draft_anchor, '''            from qwen_r9700_lab.qwen4_forced_worker import diagnostic_batch, replace_native_drafts

            forced = diagnostic_batch(input_batch, "/ie004-history")
            if forced is not None:
                rows, histories = forced
                replace_native_drafts(
                    draft_tokens[:, :num_spec_tokens], rows, histories,
                    sampler_output.sampled_token_ids, num_sampled, self.vocab_size,
                )
''' + draft_anchor)
    if trace_first_decode:
        anchor = "                        with target_forward():\n"
        if text.count(anchor) != 1:
            raise DiagnosticError("eager target trace site is ambiguous")
        text = text.replace(anchor, """                        from qwen_r9700_lab.qwen4_forced_worker import first_decode_trace

                        with (target_forward(), first_decode_trace(
                            input_batch, batch_desc.cg_mode.name,
                            "/ie004-history", "/ie004-evidence",
                        )):
""")
    if trace_head:
        anchor = "            logits = self.model_state.compute_sample_logits(sample_hidden_states)\n"
        if text.count(anchor) != 1:
            raise DiagnosticError("target head trace site is ambiguous")
        text = text.replace(anchor, """            from qwen_r9700_lab.qwen4_forced_worker import first_decode_trace

            with first_decode_trace(
                input_batch, "NONE", "/ie004-history", "/ie004-evidence", phase="head"
            ):
                logits = self.model_state.compute_sample_logits(sample_hidden_states)
""")
    if prepared_head:
        anchor = "            logits = self.model_state.compute_sample_logits(sample_hidden_states)\n"
        if text.count(anchor) != 1:
            raise DiagnosticError("prepared target head site is ambiguous")
        text = text.replace(anchor, """            from qwen_r9700_lab.qwen4_prepared_vocabulary import prepared_head_scope

            with prepared_head_scope(
                input_batch, "/ie004-tools/prepared-head-reference.json",
                "/ie004-history", "/ie004-evidence",
            ):
                logits = self.model_state.compute_sample_logits(sample_hidden_states)
""")
    compile(text, "model_runner.py", "exec")
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    with args.destination.open("x") as stream:
        stream.write(build(args.source.read_bytes()))


if __name__ == "__main__":
    main()
