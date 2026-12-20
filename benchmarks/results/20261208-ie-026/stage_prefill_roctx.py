#!/usr/bin/env python3
"""Preserve the stock runner and add a range around its existing forward."""

import argparse
from pathlib import Path

from stage_grouped_verifier_observer import stage

ANCHOR = """        with (projection_scope(input_batch, batch_desc.cg_mode.name),
              certified_prefill_scope(input_batch, batch_desc.cg_mode.name)):
"""
HOOK = """        from vllm.v1.worker.gpu.radiance_prefill_roctx import trace

        with (projection_scope(input_batch, batch_desc.cg_mode.name),
              certified_prefill_scope(input_batch, batch_desc.cg_mode.name),
              trace(input_batch, batch_desc.cg_mode.name, dummy_run)):
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    text = stage(args.source.read_bytes())
    if text.count(ANCHOR) != 1:
        raise ValueError("prefill profiling anchor moved")
    text = text.replace(ANCHOR, HOOK)
    compile(text, str(args.output), "exec")
    with args.output.open("x") as out:
        out.write(text)


if __name__ == "__main__":
    main()
