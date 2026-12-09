"""Extend the checked serial R4D convolution diagnostic through recurrence."""
import argparse
from pathlib import Path


def stage(source):
    start = source.index('        gdn_states(self.prefix,"native_serial"')
    stop = source.index("    def _forward_core_decode_spec_fused_norm(", start)
    body = source[start:stop]
    chunk_start = body.index("        fused_recurrent_gated_delta_rule_packed_decode(")
    chunk_stop = body.index("        return\n", chunk_start)
    stock = body[chunk_start:chunk_stop]
    candidate = '''        if frame is not None and frame["states"].get("single_row_r4d_applied"):
            from radiance_gdn import _gate_params, recurrent_update

            A_log, dt_bias = _gate_params(self)
            heads = self.value_dim // self.tp_size // 128
            groups = self.key_dim // self.tp_size // 128
            recurrent_update(
                q, k, v, a, b, A_log, dt_bias, ssm_state,
                core_attn_out[:1].view(1, heads, 128), starts, slots.view(1, 1),
                accepted, 1, heads, groups, 128**-0.5,
            )
            frame["states"]["single_row_r4d_recurrence_applied"] = True
        else:
''' + "".join("    " + line if line.strip() else line for line in stock.splitlines(keepends=True))
    return source[:start] + body[:chunk_start] + candidate + body[chunk_stop:] + source[stop:]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    result = stage(args.source.read_text())
    compile(result, str(args.source), "exec")
    with args.destination.open("x") as out:
        out.write(result)
