"""Add stream event marks to the historical four-token graph preparation span."""

import hashlib
from pathlib import Path
import sys


root = Path(sys.argv[1])


def edit(path, before, after):
    content = path.read_text()
    if content.count(before) != 1:
        raise ValueError(f"unexpected preparation timing anchor in {path.name}")
    content = content.replace(before, after)
    compile(content, str(path), "exec")
    path.write_text(content)


timer = root / "iteration_timing.py"
edit(timer, "def mark_graph_boundary(*, entering: bool) -> None:",
     """def mark_preparation(phase: str) -> None:
    timer = _active_timer.get()
    if timer is not None:
        timer.preparation_events[phase] = _record_event()
        timer.preparation_host_ns[phase] = perf_counter_ns()


def mark_graph_boundary(*, entering: bool) -> None:""")
edit(timer, "    host_ns: dict[str, int]\n",
     """    host_ns: dict[str, int]
    preparation_events: dict[str, torch.Event | None]
    preparation_host_ns: dict[str, int]
""")
edit(timer, '        if self.host_ns.keys() == {"offloader_sync", "graph_enqueue"}:',
     """        phases = ("dispatch", "state", "model_inputs")
        if self.graph_start is not None and all(self.preparation_events.get(p) is not None for p in phases):
            events = [self.start, *(self.preparation_events[p] for p in phases), self.graph_start]
            spans = [a.elapsed_time(b) for a, b in zip(events[:-1], events[1:], strict=True)]
            names = ("begin", *phases, "graph")
            clocks = [self.preparation_host_ns[p] for p in names]
            host = [(b - a) / 1e6 for a, b in zip(clocks[:-1], clocks[1:], strict=True)]
            logger.info(
                "Radiance preparation iteration(%d): gpu=%.4f,%.4f,%.4f,%.4f ms host=%.4f,%.4f,%.4f,%.4f ms",
                self.index, *spans, *host,
            )
        if self.host_ns.keys() == {"offloader_sync", "graph_enqueue"}:""")
edit(timer, "        self.host_ns: dict[str, int] = {}\n",
     """        self.host_ns: dict[str, int] = {}
        self.preparation_events = {}
        self.preparation_host_ns = {"begin": perf_counter_ns()}
""")
edit(timer, "            self._graph_start = _record_event()\n",
     """            self._graph_start = _record_event()
            self.preparation_host_ns["graph"] = perf_counter_ns()
""")
edit(timer, "self._graph_start, self._graph_end, self.host_ns))",
     """self._graph_start, self._graph_end, self.host_ns,
                                                 self.preparation_events, self.preparation_host_ns))""")

runner = root / "model_runner.py"
edit(runner, "        cudagraph_stats = None\n        if not dummy_run:",
     """        from vllm.v1.worker.iteration_timing import mark_preparation

        mark_preparation("dispatch")
        cudagraph_stats = None
        if not dummy_run:""")
edit(runner, "        attn_metadata = None\n        slot_mappings_by_layer = None",
     """        mark_preparation("state")
        attn_metadata = None
        slot_mappings_by_layer = None""")
edit(runner, "        # Update the EPLB meta.",
     """        mark_preparation("model_inputs")
        # Update the EPLB meta.""")

if sys.argv[2:] == ["--inner"]:
    edit(timer, 'phases = ("dispatch", "state", "model_inputs")',
         'phases = ("dispatch", "state", "attention", "embeddings", "model_inputs")')
    edit(timer, 'gpu=%.4f,%.4f,%.4f,%.4f ms host=%.4f,%.4f,%.4f,%.4f ms',
         'gpu=%.4f,%.4f,%.4f,%.4f,%.4f,%.4f ms host=%.4f,%.4f,%.4f,%.4f,%.4f,%.4f ms')
    edit(runner, "        input_ids = input_batch.input_ids\n        inputs_embeds = None",
         '        mark_preparation("attention")\n'
         '        input_ids = input_batch.input_ids\n        inputs_embeds = None')
    edit(runner, '        model_inputs = {\n            "input_ids": input_ids,',
         '        mark_preparation("embeddings")\n'
         '        model_inputs = {\n            "input_ids": input_ids,')

shell = root / "run.sh"
source = shell.read_text()
a = "for lane in a1 b1 b2 a2; do"
if source.count(a) != 2:
    raise ValueError("expected staged transport crossover controller")
source = source.replace(a, "for lane in a1 b1; do").replace(
    f" qwen4-engram-io_uring-{root.name}-b2 qwen4-engram-io_uring-{root.name}-a2", ""
)
shell.write_text(source)
for lane in ("a1", "b1"):
    manifest = root / lane / "inputs.sha256"
    paths = [Path(line.split("  ", 1)[1]) for line in manifest.read_text().splitlines()]
    manifest.write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in paths))
