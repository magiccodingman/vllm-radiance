"""Stage the layer-zero single-row R4D convolution diagnostic."""
import argparse
from pathlib import Path


def stage(source):
    i = source.index("        gdn_states(self.prefix,\"native_serial\"")
    j = source.index('        gdn_rows(self.prefix,"convolution",mixed_qkv_non_spec)', i)
    start = source.index("        mixed_qkv_non_spec = causal_conv1d_update(", i, j)
    stock = source[start:j]
    candidate = '''        frame = conv_active(self.prefix)
        if frame is not None and frame["positions"] in ([14], [26]):
            if (num_actual_tokens != 1 or conv_state.shape[-1] != 3
                    or mixed_qkv.shape != (1, 5120) or self.activation not in ("silu", "swish")
                    or self.head_k_dim != 128 or self.head_v_dim != 128):
                raise ValueError("single-row R4D diagnostic descriptor mismatch")
            from radiance_gdn import conv_update

            slots = non_spec_state_indices_tensor[:1]
            starts = torch.tensor([0, 1], dtype=torch.int32, device=mixed_qkv.device)
            accepted = torch.ones(1, dtype=torch.int32, device=mixed_qkv.device)
            q, k, v = conv_update(
                mixed_qkv, conv_weights, self.conv1d.bias, conv_state, 3,
                slots, accepted, starts, 1, 1, self.value_dim // self.tp_size // 128,
                self.key_dim // self.tp_size // 128, 1,
            )
            mixed_qkv_non_spec = torch.cat([x.flatten(1) for x in (q, k, v)], dim=1)
            frame["states"]["single_row_r4d_applied"] = True
        else:
''' + "".join("    " + line if line.strip() else line for line in stock.splitlines(keepends=True))
    return source[:start] + candidate + source[j:]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    candidate = stage(args.source.read_text())
    compile(candidate, str(args.source), "exec")
    with args.destination.open("x") as out:
        out.write(candidate)
