"""Selected ROCm dispatch observation for a few single-request prefills."""

from contextlib import contextmanager
import os
from pathlib import Path

from vllm.v1.worker.gpu.radiance_roctx_library import load_roctx

_MARKS = 0
_LIMIT = 8
_LENGTHS = {2016, 2056}


@contextmanager
def trace(batch, mode, dummy_run):
    global _MARKS
    root = os.getenv("RADIANCE_GROUPED_OBSERVER_DIR")
    if (dummy_run or not root or not batch.has_prefill or batch.num_reqs != 1
            or _MARKS >= _LIMIT or not (Path(root) / "roctx-enabled").is_file()
            or int(batch.prefill_len_np[0]) not in _LENGTHS):
        yield
        return

    import torch.distributed as dist

    rank = dist.get_rank()
    step, _MARKS = _MARKS, _MARKS + 1
    length = int(batch.prefill_len_np[0])
    prior = int(batch.num_computed_prefill_tokens_np[0])
    label = f"radiance-prefill-r{rank}-s{step}-p{length}-prior{prior}-rows{batch.num_tokens}-{mode}"
    library = load_roctx()
    if library.roctxProfilerResume(0):
        raise RuntimeError("could not resume selected ROCm trace")
    try:
        library.roctxRangePushA(label.encode("ascii"))
        try:
            yield
        finally:
            library.roctxRangePop()
    finally:
        if library.roctxProfilerPause(0):
            raise RuntimeError("could not pause selected ROCm trace")
