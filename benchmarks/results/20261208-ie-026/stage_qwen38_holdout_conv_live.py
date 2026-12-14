"""Stage one authenticated serial layer-zero convolution intervention."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from assess_qwen38_conv_arithmetic import digest, load

SOURCE = "2d7f9ecdf121a921ee9493c4b81a40a7ca0f0bd1fef4ab6ad3c67b7a530a8979"
POSITION = 12
OPERANDS = ("current", "history", "weight", "bias")


def contract(capture, replay, *, layer=0, verifier=None):
    if layer == 5:
        receipt = json.loads((replay / "replay-sanitized.json").read_bytes())
        if receipt["layer"] != layer or receipt["position"] != POSITION:
            raise ValueError("batched native replay site changed")
        receipts = receipt["convolution"]
    else:
        raw = (replay / "native.json").read_bytes()
        if layer in (9, 12, 13, 14, 16, 17):
            header, _, raw = raw.partition(b"\n")
            if header != f"layer {layer}".encode("ascii"):
                raise ValueError("native replay site changed")
        receipts = json.loads(raw)
    if (replay / "exit-status.txt").read_text().strip() != "0":
        raise ValueError("unrestored native replay")
    expected = {}
    for rank in (0, 1):
        matches = {row["mode"]: row for row in receipts
                   if row["rank"] == rank and row["position"] == POSITION}
        candidate = matches["control"]["single_row_r4d"]
        if (set(matches) != {"control", "mtp"} or not all(row["exact"] for row in matches.values())
                or candidate["candidate_vs_verifier_different"] != 0
                or not candidate["stock_state_equals_logical_next"]
                or not candidate["candidate_state_equals_stock"]):
            raise ValueError(f"incomplete native repair qualification at rank {rank}")
        serial, _ = load(capture, "control", rank, POSITION, layer=layer)
        verifier_entry, qkv = load(verifier or capture, "mtp", rank, POSITION, layer=layer)
        operands = lambda entry: {k: digest(entry[k]) if entry[k] is not None else None for k in OPERANDS}
        expected[rank] = operands(serial)
        if expected[rank] != operands(verifier_entry):
            raise ValueError("serial and verifier convolution operands differ")
        expected[rank]["qkv"] = digest(qkv)
    return expected


def stage(source, capture, replay):
    if sha256(source.read_bytes()).hexdigest() != SOURCE:
        raise ValueError("observer source drift")
    text = source.read_text()
    start = text.index("        mixed_qkv_non_spec = causal_conv1d_update(", text.index("conv_history(self.prefix"))
    end = text.index('        gdn_rows(self.prefix,"convolution",mixed_qkv_non_spec)', start)
    stock = text[start:end]
    patch = '''        frame = conv_active(self.prefix)
        if frame is not None and frame["positions"] == [12]:
            from ie026_native_trace import digest
            from radiance_gdn import conv_update
            from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

            rank = get_tensor_model_parallel_rank()
            if (get_tensor_model_parallel_world_size() != 2 or self.tp_size != 2 or self.tp_rank != rank
                    or frame["indices"] != [0] or num_actual_tokens != 1
                    or mixed_qkv.shape != (1, 5120) or conv_state.shape[-1] != 3
                    or self.activation not in ("silu", "swish")
                    or self.head_k_dim != 128 or self.head_v_dim != 128):
                raise ValueError("held-out single-row R4D descriptor mismatch")
            expected = CONTRACT[rank]
            history = [plane[0] for plane in frame["rows"]["convolution_operands"]]
            if (digest(mixed_qkv[0]) != expected["current"]
                    or history != [expected[k] for k in ("history", "weight", "bias")]):
                raise ValueError("held-out live convolution operands changed")
            slots = non_spec_state_indices_tensor[:1]
            slot = int(slots[0])
            expected_next = torch.cat((conv_state[slot, :, 1:], mixed_qkv[0, :, None]), dim=1)
            starts = torch.tensor([0, 1], dtype=torch.int32, device=mixed_qkv.device)
            accepted = torch.ones(1, dtype=torch.int32, device=mixed_qkv.device)
            parts = conv_update(
                mixed_qkv, conv_weights, self.conv1d.bias, conv_state, 3, slots,
                accepted, starts, 1, 1, self.value_dim // self.tp_size // 128,
                self.key_dim // self.tp_size // 128, 1,
            )
            mixed_qkv_non_spec = torch.cat([part.flatten(1) for part in parts], dim=1)
            if (digest(mixed_qkv_non_spec[0]) != expected["qkv"]
                    or digest(conv_state[slot]) != digest(expected_next)):
                raise ValueError("held-out live convolution missed its output or state oracle")
            frame["states"]["heldout_conv_applied"] = True
        else:
'''
    body = patch.replace("CONTRACT", repr(contract(capture, replay)))
    body += "".join(f"    {line}" for line in stock.splitlines(keepends=True))
    staged = text[:start] + body + text[end:]
    compile(staged, str(source), "exec")
    source.write_text(staged)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "capture", "replay"):
        parser.add_argument(name, type=Path)
    stage(**vars(parser.parse_args()))
