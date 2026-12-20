"""Add private recurrence input/output capture to the verified serial candidate."""
import argparse
from pathlib import Path


def stage(source):
    start = source.index('        gdn_states(self.prefix,"native_serial"')
    stop = source.index("    def _forward_core_decode_spec_fused_norm(", start)
    body = source[start:stop]
    a = "        out_buf = core_attn_out[:num_actual_tokens].unsqueeze(1)\n"
    b = "        return\n"
    if body.count(a) != 1 or body.count(b) != 1:
        raise ValueError("serial recurrence anchors changed")
    body = body.replace(a, '''        from qwen38_recurrent_capture import before, after

        recurrence_slots = non_spec_state_indices_tensor[:num_actual_tokens]
        recurrence = before(frame, mixed_qkv_non_spec, a, b, self.A_log, self.dt_bias,
                            conv_state, ssm_state, recurrence_slots)
'''+a)
    body = body.replace(b, "        after(recurrence, out_buf, ssm_state, recurrence_slots)\n"+b)
    return source[:start] + body + source[stop:]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    result = stage(args.source.read_text())
    compile(result, str(args.source), "exec")
    with args.destination.open("x") as out:
        out.write(result)
