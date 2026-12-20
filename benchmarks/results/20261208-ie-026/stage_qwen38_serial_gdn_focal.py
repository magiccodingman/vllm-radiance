"""Attach the focal stage observer to the exact stock and serial R4D paths."""

import argparse
from hashlib import sha256
from pathlib import Path

from stage_qwen38_holdout_recurrent import replace

STOCK = "05cc80646bf5f91cac2589e9780b7c8071f639f85203612c80a4886135d2065c"
R4D = "de9414d180110731cf40610e19a1b1cfa6fd2768c3490269038786adf4f85f75"
HYBRID = "7ae7964078732a2d44de8412a11bd939a7f72ff2731d7e5852bcc78ae731d3b0"


def stage(raw, role, *, retain_recurrence=False):
    if retain_recurrence and role != "stock":
        raise ValueError("capture the independent replay operands from stock")
    if sha256(raw).hexdigest() != {"stock": STOCK, "r4d": R4D, "hybrid": HYBRID}[role]:
        raise ValueError("serial GDN focal source drift")
    source = raw.decode()
    if role == "stock":
        start = source.index("    def _forward_core_decode_non_spec(")
        stop = source.index("    def _forward_core_decode_spec_fused_norm(", start)
        body = source[start:stop]
        marker = "        mixed_qkv_non_spec = causal_conv1d_update("
        slots = "non_spec_state_indices_tensor[:num_actual_tokens]"
        packed = "mixed_qkv_non_spec"
        output = "out_buf"
        end = "        return\n"
    else:
        start = source.index('    if kind == "serial-verify":')
        stop = source.index("    # ---- speculative decode:", start)
        body = source[start:stop]
        marker = "        starts = torch.tensor("
        slots, packed, output = "sidx", "torch.cat([x.flatten(1) for x in (q, k, v)], dim=1)", "core_attn_out"
        end = "        _first(kind)\n"
        if role == "hybrid":
            packed = "packed"
            end = '        _first("serial-stock-conv-r4d-recurrence")\n'
    body = replace(body, marker, f'''        import qwen38_serial_gdn_focal as focal
        focal_frame = focal.active(self.prefix)
        if focal_frame is not None:
            focal_slot = focal.entry(focal_frame, mixed_qkv, a, b, conv_state, ssm_state, {slots})
{marker}''')
    body = replace(body, end, f'''        if focal_frame is not None:
            focal.result(focal_frame, focal_slot, {packed}, {output}, conv_state, ssm_state)
{end}''')
    if retain_recurrence:
        before = "        fused_recurrent_gated_delta_rule_packed_decode("
        body = replace(body, before, f"""        retained = None
        if focal_frame is not None:
            from qwen38_recurrent_capture import snapshot
            retained = snapshot(dict(packed=mixed_qkv_non_spec, a=a, b=b,
                                     A_log=self.A_log, dt_bias=self.dt_bias,
                                     entry_state=ssm_state[focal_slot]))
{before}""")
        marker = "        if focal_frame is not None:\n            focal.result("
        body = replace(body, marker, f"""        if retained is not None:
            from qwen38_recurrent_capture import after
            after(retained, out_buf, ssm_state, {slots})
{marker}""")
    result = source[:start] + body + source[stop:]
    compile(result, f"<serial GDN {role} observer>", "exec")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("stock", "r4d", "hybrid"))
    parser.add_argument("source", type=Path)
    parser.add_argument("--retain-recurrence", action="store_true")
    args = parser.parse_args()
    print(stage(args.source.read_bytes(), args.role, retain_recurrence=args.retain_recurrence), end="")
