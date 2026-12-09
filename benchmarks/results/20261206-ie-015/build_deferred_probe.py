"""Prepare the bounded deferred IE-015 overlay from a retained IE-013 worker."""
import ast
from pathlib import Path
import sys


RUNNER = '''
                    from ie015_probe import arm
                    arm(self, get_forward_context(), input_batch)
'''

MODEL = '''
    from vllm.forward_context import get_forward_context

    capture = getattr(get_forward_context(), "ie015_capture", None)
    if capture is not None and layer.layer_idx in (0, 3, 7, 15, 23, 31):
        arena, request, row, geometry = capture
        arena.record(request, f"{layer.layer_idx}:{stage}", value[row].detach().contiguous(),
                     row=row, geometry=geometry)
'''

ADAPTER = '''"""Private diagnostic forward hook. All device reads drain in a later request."""
import json
from pathlib import Path

import torch

from qwen_r9700_lab.deferred_capture import DeferredCapture
from qwen_r9700_lab.forced_peer_geometry import ScheduledPeer, owned_prefill_row

ROOT = Path("/width-layer-captures")


def arm(worker, context, batch):
    path = ROOT / "ie015-plan.json"
    if not path.is_file():
        return
    rank = torch.distributed.get_rank()
    plan = json.loads(path.read_text())
    state = getattr(worker, "_ie015", None)
    if batch.req_ids and any("ie015-drain" in req for req in batch.req_ids):
        if state is not None and not state[1].flushed:
            from importlib.util import find_spec
            if find_spec("ie015_gdn_probe") is not None:
                from ie015_gdn_probe import drain_prepared
                drain_prepared(state[1], ROOT / f'{state[0]}-prepared-rank-{rank}.json')
            state[1].flush(ROOT / f'{state[0]}-rank-{rank}.jsonl')
        return
    if state is not None and state[0] == plan["attempt"]:
        return
    if len(batch.req_ids) != 2:
        return
    offsets = list(map(int, batch.query_start_loc_np[:3]))
    slots = [
        ScheduledPeer(req, offsets[i], offsets[i + 1] - offsets[i],
                      int(batch.num_computed_tokens_np[i]))
        for i, req in enumerate(batch.req_ids)
    ]
    row = owned_prefill_row(slots, **plan["geometry"])
    if row is None:
        return
    arena = DeferredCapture(batch.positions.device)
    worker._ie015 = (plan["attempt"], arena)
    geometry = [slot.rows for slot in slots]
    context.ie015_capture = arena, plan["geometry"]["focal"], row, geometry
    arena.record(plan["geometry"]["focal"], "logical-position", batch.positions[row:row+1],
                 row=row, geometry=geometry)
'''


FINAL = """
        from vllm.forward_context import get_forward_context

        capture = getattr(get_forward_context(), "ie015_capture", None)
        if capture is not None:
            arena, request, row, geometry = capture
            values = (("final:hidden", hidden_states), ("final:pending", block_output),
                      ("final:injection", injection), ("final:sample", sample_hidden_states))
            for stage, value in values:
                if value is not None:
                    arena.record(request, stage, value[row].detach().contiguous(),
                                 row=row, geometry=geometry)
"""


def insert(path, anchor, addition, *, before=False):
    source = path.read_text()
    if source.count(anchor) != 1:
        raise ValueError(f"{path} does not have the expected unique overlay anchor")
    result = addition + anchor if before else anchor + addition
    source = source.replace(anchor, result, 1)
    compile(source, str(path), "exec")
    path.write_text(source)


def verify_retained_worker(root):
    """Validate the retained canonical helper ABI before building an overlay."""
    package = root / "qwen_r9700_lab"
    for name in ("canonical", "deferred_capture", "forced_peer_geometry", "natural_telemetry"):
        path = package / f"{name}.py"
        compile(path.read_text(), str(path), "exec")
    worker = package / "qwen4_forced_worker.py"
    capture, = (node for node in ast.parse(worker.read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name == "capture_raw_logits")
    arguments = [arg.arg for arg in (*capture.args.args, *capture.args.kwonlyargs)]
    if "all_ranks" not in arguments:
        raise ValueError("retain the IE-013 capture_raw_logits ABI with all_ranks support")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    verify_retained_worker(root)
    tail = sys.argv[2:] == ["--tail"]
    row_producer = sys.argv[2:] == ["--row-producer"]
    model_probe = MODEL.replace("(0, 3, 7, 15, 23, 31)", "range(32, 40)") if tail else MODEL
    if row_producer:
        model_probe = MODEL.replace(
            "layer.layer_idx in (0, 3, 7, 15, 23, 31)",
            '((stage == "input" and 0 <= layer.layer_idx <= 36) or '
            '(layer.layer_idx == 36 and stage == "attention-input"))',
        )
    insert(root / "model_runner.py",
           "                    get_forward_context().radiance_trace_requests = trace_rows\n", RUNNER)
    insert(root / "model.py",
           "def _phase2_width_layer_capture(layer, stage, value, positions, input_ids):\n", model_probe)
    if tail:
        insert(root / "model.py",
               "        if self.use_hc_sequence_parallel:\\n            if self._mtp_hidden_buffer is not None:\\n".replace("\\n", "\n"),
               FINAL, before=True)
    (root / "ie015_probe.py").write_text(ADAPTER)
