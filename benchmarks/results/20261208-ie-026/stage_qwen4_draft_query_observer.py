"""Stage the first-query observer on the pinned DFlash2 speculator."""

import argparse
from hashlib import sha256
from pathlib import Path

SOURCE_SHA256 = "4da44961cbf751814360b36137a94366647aa3e0d4106d56f53407b3ab116f80"
READ_ANCHOR = "        model_output = self._run_model(\n"
READ_HOOK = """        from vllm.v1.worker.gpu.radiance_grouped_observer import observe_draft_cache
        observe_draft_cache(self, cudagraph_runtime_mode.name, attn_metadata)
"""
ANCHOR = "        candidate_ids, scores = self._prepare_candidates(model_output, num_reqs)\n"
HOOK = """        from vllm.v1.worker.gpu.radiance_grouped_observer import observe_draft_query
        observe_draft_query(self, cudagraph_runtime_mode.name, model_output, candidate_ids, scores)
"""


def stage(source):
    if sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError("installed DFlash2 speculator source changed")
    text = source.decode()
    if text.count(ANCHOR) != 1 or text.count(READ_ANCHOR) != 1:
        raise ValueError("DFlash2 candidate observation anchor moved")
    return text.replace(ANCHOR, ANCHOR + HOOK).replace(READ_ANCHOR, READ_HOOK + READ_ANCHOR)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    patched = stage(args.source.read_bytes())
    compile(patched, str(args.output), "exec")
    with args.output.open("x") as stream:
        stream.write(patched)
