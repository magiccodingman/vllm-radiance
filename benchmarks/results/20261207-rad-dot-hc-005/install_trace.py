"""Install passive hooks against exact retained source anchors."""
from pathlib import Path
import sys


def change(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"non-unique anchor: {old}")
    return source.replace(old, new, 1)


root, driver = map(Path, sys.argv[1:])
model = root / "model.py"
s = model.read_text()
anchor = """        hidden_states, block_input, injection = mlp_hc.combine_and_mix(
            hidden_states, attn_out, injection
        )"""
s = change(s, anchor, """        if self.layer_idx == 3:
            from passive_hc import begin, record
            from vllm.forward_context import get_forward_context

            hc_context = get_forward_context()
            begin(hc_context, positions, input_ids)
            record("residual", hidden_states)
            record("attention", attn_out)
            record("injection", injection)
        try:
            hidden_states, block_input, injection = mlp_hc.combine_and_mix(
                hidden_states, attn_out, injection
            )
            if self.layer_idx == 3:
                record("result-residual", hidden_states)
                record("result-mlp-input", block_input)
                record("result-injection", injection)
        finally:
            if self.layer_idx == 3:
                hc_context.radiance_hc_event = None""")
model.write_text(s)

hc = root / "hyperconnection.py"
s = change(hc.read_text(), "logger = init_logger(__name__)",
           "from passive_hc import record as _hc_observe\n\nlogger = init_logger(__name__)")
s = change(s, "    if 1 <= residual.shape[0] <= max_tokens:\n        return rocm_aiter_ops.hc_two_stage_combine_and_mix(",
           '    if 1 <= residual.shape[0] <= max_tokens:\n        _hc_observe("dispatch", route="aiter-two-stage", rows=residual.shape[0], max_tokens=max_tokens)\n        return rocm_aiter_ops.hc_two_stage_combine_and_mix(')
s = change(s, "    out, xn = _hc_combine_norm(",
           '    _hc_observe("dispatch", route="two-stage-large-fallback", rows=residual.shape[0], max_tokens=max_tokens)\n    out, xn = _hc_combine_norm(')
for marker, stage in (
    ("    down = rocm_unquantized_gemm_impl(xn, w_down_inject)", "normalize"),
    ("    lowrank = _hc_silu(down[:, :hc_lowrank], hc_count)", "down"),
    ("    gate = rocm_unquantized_gemm_impl(lowrank, w_up)", "silu"),
    ("    block_input = _hc_gate_mix(xn, gate, hc_count)", "up"),
):
    name = dict(normalize="xn", down="down", silu="lowrank", up="gate")[stage]
    s = change(s, marker, f'    _hc_observe("{stage}", {name})\n' + marker)
head, tail = s.split("    def combine_and_mix(", 1)
tail = change(tail, "        hidden_states, xn = hc_combine_norm(",
              '        _hc_observe("dispatch", route="regular", rows=hidden_states.shape[0], max_tokens=self.hc_two_stage_max_tokens)\n        hidden_states, xn = hc_combine_norm(')
for marker, stage, name in (
    ('        self._radiance_trace_hc("normalized", xn)', "normalize", "xn"),
    ('        self._radiance_trace_hc("down", lowrank)', "down", "lowrank"),
    ('        self._radiance_trace_hc("activation", lowrank)', "silu", "lowrank"),
    ('        self._radiance_trace_hc("up", gate)', "up", "gate"),
):
    tail = change(tail, marker, f'        _hc_observe("{stage}", {name})\n' + marker)
tail = change(tail, "        block_input = hc_gate_mix(xn, gate, self.hc_count)",
              '        _hc_observe("up-dispatch", route="batch-invariant" if _RADIANCE_QWEN4_INVARIANT_KV else "module")\n        block_input = hc_gate_mix(xn, gate, self.hc_count)')
hc.write_text(head + "    def combine_and_mix(" + tail)

s = change(driver.read_text(), '    solo = label.startswith("solo-")',
           '''    marker = dest / "captures/hc-active"
    if label.endswith("-trace"):
        marker.write_text(f"{label} ie004-{keys[1]}\\n")
    solo = label.startswith("solo-")''')
driver.write_text(change(s, '        plan_path.unlink(missing_ok=True)',
                         '        plan_path.unlink(missing_ok=True)\n        marker.unlink(missing_ok=True)'))
for path in (model, hc, driver, root / "passive_hc.py"):
    compile(path.read_text(), str(path), "exec")
