"""Restrict retained forward probes to the authenticated Timestamp owner."""
from pathlib import Path
import sys


def change(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"non-unique source anchor: {old}")
    return source.replace(old, new, 1)


root = Path(sys.argv[1])
driver = Path(sys.argv[2])
model = root / "model.py"
source = model.read_text()
source = change(source, 'case, raw_position, raw_token = marker.read_text().split()',
                'case, raw_position, owner = marker.read_text().split()')
source = change(source, 'rows = ((pos >= position) & (pos < position + 8)).nonzero().flatten().tolist()',
                '''from qwen_r9700_lab.natural_telemetry import exact_native_id

    candidates = getattr(get_forward_context(), "radiance_trace_requests", {})
    rows = [
        row for row in ((pos >= position) & (pos <= position + 1)).nonzero().flatten().tolist()
        if row in candidates and exact_native_id(candidates[row], owner)
    ]''')
source = change(source, '        if self.layer_idx in (1, 2, 35):\n            _phase2_width_layer_capture(self, "pre-attention-mix", hidden_states, positions, input_ids)',
                '        _phase2_width_layer_capture(self, "pre-attention-mix", hidden_states, positions, input_ids)')
old = '            if self.layer_idx in (2, 35) and block_input.shape[0] == positions.shape[-1]:'
if source.count(old) != 2:
    raise ValueError("expected both MLP dispatch paths")
source = source.replace(old, '            if block_input.shape[0] == positions.shape[-1]:')
model.write_text(source)

gdn = root / "qwen_gdn_linear_attn.py"
source = change(gdn.read_text(), 'index for index in (1, 2) if f".layers.{index}." in self.prefix',
                'index for index in (0, 1, 2) if f".layers.{index}." in self.prefix')
source = change(source, 'self, pool, slots, starts, *, indices=None, accepted=None, after=False',
                'self, pool, slots, starts, *, indices=None, accepted=None, after=False, kind="recurrent"')
source = change(source, 'phase="write" if after else "read", verifier_offset=offset',
                'phase="write" if after else "read", kind=kind, verifier_offset=offset')
anchor = '        a = a[:num_actual_tokens]\n\n        # 1. Convolution sequence transformation'
source = change(source, anchor, '''        a = a[:num_actual_tokens]

        if (spec_sequence_masks is None and non_spec_query_start_loc is not None
                and non_spec_state_indices_tensor is not None):
            for kind, pool in (("convolution", conv_state), ("recurrent", ssm_state)):
                self._radiance_gdn_entry_state(
                    pool, non_spec_state_indices_tensor, non_spec_query_start_loc,
                    kind=kind,
                )
        # 1. Convolution sequence transformation''')
gdn.write_text(source)

source = driver.read_text()
source = change(source, '        histories.append(ForcedHistory(tuple(prefix), tuple(suffix)))',
                '''        if peer == 0 and label.startswith("short-"):
            prefix = prefix[:-256]
        histories.append(ForcedHistory(tuple(prefix), tuple(suffix)))''')
source = change(source, '    solo = label.startswith("solo-")',
                '''    marker = dest / "captures/active"
    if label.endswith("-trace"):
        marker.write_text(f"{label} 12297 ie004-{keys[1]}\\n")
    solo = label.startswith("solo-")''')
source = change(source, '        plan_path.unlink(missing_ok=True)',
                '        plan_path.unlink(missing_ok=True)\n        marker.unlink(missing_ok=True)')
driver.write_text(source)
for path in (gdn, model, driver):
    compile(path.read_text(), str(path), "exec")
