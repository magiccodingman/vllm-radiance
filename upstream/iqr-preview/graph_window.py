"""Bounded experiment for the pinned V2 model runner, single-worker TP1 only."""

import hashlib
from pathlib import Path

PIN = "e2f26f908896eea20fb6bf9f7aec46802a7015fb9844244b5b6986b79c945841"
LIMIT = 16384


def pick(bounds, n):
    # The CPU upper bound includes scheduled verification rows, before rejects.
    if n <= 0 or bounds is None or len(bounds) < n:
        return False
    live = bounds[:n]
    return int(live.min()) > 0 and int(live.max()) <= LIMIT


def capture(manager, model, state, *args, **kwargs):
    from copy import copy

    if state.max_model_len != 262144 or manager.ubatch_runner is not None:
        raise ValueError("unsupported secondary capture")
    short = copy(state)
    short.model_config = copy(state.model_config)
    short.model_config.max_model_len = LIMIT
    if short.max_model_len != LIMIT or state.max_model_len != 262144:
        raise RuntimeError("secondary capture changed the original ceiling")
    manager.capture(model, state, *args, **kwargs)
    full = manager.graphs
    manager.graphs = {}
    try:
        manager.capture(model, short, *args, **kwargs)
        if not full or full.keys() != manager.graphs.keys():
            raise RuntimeError("incomplete secondary capture")
        manager.short_graphs = manager.graphs
    finally:
        manager.graphs = full
    manager.short_selected = None


def replay(manager, desc, batch):
    small = pick(batch.seq_lens_cpu_upper_bound, batch.num_reqs)
    if small != manager.short_selected:
        print("IQWINDOW", LIMIT if small else 262144, flush=True)
        manager.short_selected = small
    if not small:
        return manager.run_fullgraph(desc)
    full = manager.graphs
    manager.graphs = manager.short_graphs
    try:
        return manager.run_fullgraph(desc)
    finally:
        manager.graphs = full


def stage(directory):
    raw = (directory / "model_runner.py").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("unexpected V2 runner")
    source = raw.decode()
    for old, new in [
        (
            "self.cudagraph_manager.capture(\n",
            "from graph_window import capture\n                    capture(self.cudagraph_manager,\n",
        ),
        (
            "model_output = self.cudagraph_manager.run_fullgraph(batch_desc)",
            "from graph_window import replay\n            model_output = replay(self.cudagraph_manager, batch_desc, input_batch)",
        ),
    ]:
        if source.count(old) != 1:
            raise ValueError("ambiguous V2 hook")
        source = source.replace(old, new)
    compile(source, "window.py", "exec")
    (directory / "window.py").write_text(source)


if __name__ == "__main__":
    import sys

    stage(Path(sys.argv[1]))
