"""Check direct writes by the experimental serial GDN route on a held-out fixture."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import radiance_gdn as gdn
from assess_qwen38_conv_arithmetic import digest, load as load_conv
from assess_qwen38_holdout_recurrent import compare, load as load_recurrent, require
from replay_qwen38_conv_native import bounded_storage


def run(convolution, recurrence, rank):
    layer, position = 17, 12
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    operands, _ = load_conv(convolution, "control", rank, position, layer=layer)
    serial = load_recurrent(recurrence, recurrence, "control", rank, layer=layer)
    verifier = load_recurrent(recurrence, convolution, "mtp", rank, layer=layer)
    require(all(compare(serial, verifier)["operands_exact"].values()), "unmatched recurrence")
    conv = bounded_storage((4, 5120, 3), operands["storage_strides"],
                           dtype=torch.bfloat16, device=device)
    state = bounded_storage((4, 24, 128, 128), (524288, 16384, 128, 1),
                            dtype=torch.float32, device=device)
    x = bounded_storage((1, 5120), operands["mixed_strides"], dtype=torch.bfloat16, device=device)
    x[0].copy_(operands["current"])
    a, b = (serial[key][:1].to(device) for key in ("a", "b"))
    out = torch.empty((1, 24, 128), dtype=torch.bfloat16, device=device)
    dst = 2
    conv.fill_(0.25)
    state.fill_(-0.25)
    conv[dst].copy_(operands["history"])
    state[dst].copy_(serial["entry_state"])
    before = tuple(digest(cache) for cache in (conv, state))
    peers = tuple(digest(cache[[0, 1, 3]]) for cache in (conv, state))
    bias = operands["bias"]
    owner = SimpleNamespace(
        tp_size=2, num_v_heads=48, num_k_heads=16, head_k_dim=128, head_v_dim=128,
        conv_kernel_size=4, activation="silu", kv_cache=(conv, state),
        conv1d=SimpleNamespace(weight=operands["weight"].to(device).unsqueeze(1),
                               bias=None if bias is None else bias.to(device)),
        A_log=serial["A_log"].to(device), dt_bias=serial["dt_bias"].to(device),
    )
    metadata = SimpleNamespace(num_actual_tokens=1, num_prefills=0, num_decodes=1,
                               num_spec_decodes=0, spec_sequence_masks=None)
    require(gdn.SERIAL_VERIFY and gdn.ALL, "experimental GDN route disabled")
    with patch.object(gdn, "_metadata", return_value=metadata), patch.object(gdn, "_conv_dim_first", True):
        for slots in ([0], [-1], [4], [dst, dst]):
            metadata.non_spec_state_indices_tensor = torch.tensor(slots, device=device, dtype=torch.int32)
            require(not gdn.forward_core_fused(owner, x, b, a, out), "invalid slot was admitted")
        require(before == tuple(digest(cache) for cache in (conv, state)), "rejection changed cache")
        metadata.non_spec_state_indices_tensor = torch.tensor([dst], device=device, dtype=torch.int32)
        with patch.object(gdn, "SERIAL_VERIFY", False):
            require(not gdn.forward_core_fused(owner, x, b, a, out), "flag-off serial route dispatched")
        require(before == tuple(digest(cache) for cache in (conv, state)), "flag-off changed cache")
        require(gdn.forward_core_fused(owner, x, b, a, out), "valid descriptor was refused")
    expected_conv = torch.cat((operands["history"][:, 1:], operands["current"][:, None]), dim=1)
    require(digest(conv[dst]) == digest(expected_conv), "logical convolution state changed")
    require(digest(state[dst]) == digest(verifier["next_state"]), "verifier next state mismatch")
    require(digest(out[0]) == digest(verifier["native_output"][0]), "verifier output mismatch")
    require(peers == tuple(digest(cache[[0, 1, 3]]) for cache in (conv, state)),
            "direct update overwrote peer slots")
    return dict(rank=rank, layer=layer, position=position, relocated_slot=dst,
                invalid_slot_controls=4, flag_off_preserved=True,
                convolution_state_exact=True, recurrent_state_exact=True,
                verifier_output_exact=True, untouched_peer_slots_exact=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("convolution", type=Path)
    parser.add_argument("recurrence", type=Path)
    args = parser.parse_args()
    print(json.dumps([run(args.convolution, args.recurrence, rank) for rank in (0, 1)], indent=2))
