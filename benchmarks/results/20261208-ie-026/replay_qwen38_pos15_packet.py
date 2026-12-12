"""Replay genuine packets and compare row14 carry, row15 next-state and output by digest."""

import argparse, json
from pathlib import Path
import torch
from assess_qwen38_conv_arithmetic import digest
from radiance_gdn import recurrent_update
from vllm.third_party.flash_linear_attention.ops import (
    fused_recurrent_gated_delta_rule_packed_decode,
)


def replay_native_rows(packet, start, width, entry, *, accepted=1):
    """Run native recurrence in a compact pool preserving the observed read column."""
    if not 0 <= start < start + width <= 4 or not 1 <= accepted <= width:
        raise ValueError("invalid native packet slice or accepted column")
    v = packet["values"]
    indexes = slice(start, start + width)
    q, k, val, a, b = [
        v[key][indexes].contiguous().cuda() for key in ("q", "k", "v", "a", "b")
    ]
    assert (
        q.shape == (width, 8, 128)
        and k.shape == q.shape
        and val.shape == (width, 24, 128)
    )
    state = torch.zeros(
        (width + 1, 24, 128, 128), dtype=entry.dtype, device=q.device
    )
    state[accepted].copy_(entry)
    o = torch.empty_like(val)
    slots = torch.arange(1, width + 1, dtype=torch.int32, device=q.device)[None]
    cu = torch.tensor([0, width], device=q.device, dtype=torch.int32)
    acc = torch.full_like(cu[:1], accepted)
    kw = {}
    if packet["gated"]:
        kw = {
            "z_gate": v["z_gate"][indexes].cuda(),
            "norm": (
                v["norm_weight"].cuda(),
                v["norm_eps"].item(),
                v["norm_activation"].item(),
            ),
        }
    recurrent_update(
        q,
        k,
        val,
        a,
        b,
        v["A_log"].cuda(),
        v["dt_bias"].cuda(),
        state,
        o,
        cu,
        slots,
        acc,
        1,
        24,
        8,
        128**-0.5,
        **kw,
    )
    return o.cpu(), state.cpu()


def replay_verifier(packet, rank, *, verify_row=None):
    """Reproduce the four-row launch and independently replay its prefix and focal row."""
    v = packet["values"]
    torch.cuda.set_device(rank)

    def run(start, width, entry):
        return replay_native_rows(packet, start, width, entry)

    dense, pool = run(0, 4, v["packet_entry"])
    if any(
        digest(x) != digest(y)
        for x, y in (
            (dense, v["native_output"]),
            (pool[1], v["entry_state"]),
            (pool[2], v["next_state"]),
        )
    ):
        raise ValueError("genuine four-row replay failed")
    prefix, pp = run(0, 1, v["packet_entry"])
    focal, pf = run(1, 1, v["entry_state"])
    if any(
        digest(x) != digest(y)
        for x, y in (
            (prefix[0], dense[0]),
            (pp[1], pool[1]),
            (focal[0], dense[1]),
            (pf[1], pool[2]),
        )
    ):
        raise ValueError("isolated prefix or focal row failed to reproduce packet")

    if verify_row is not None:
        if verify_row not in (2, 3):
            raise ValueError("additional verification requires a later packet row")
        before, before_pool = run(0, verify_row, v["packet_entry"])
        row, row_pool = run(verify_row, 1, pool[verify_row])
        if any(
            digest(x) != digest(y)
            for x, y in (
                (before, dense[:verify_row]),
                (before_pool[verify_row], pool[verify_row]),
                (row[0], dense[verify_row]),
                (row_pool[1], pool[verify_row + 1]),
            )
        ):
            raise ValueError("later packet prefix, focal output or state differs")
    return dense, pool


def verify_committed_packet(packet, rank, accepted, state_digests):
    """Match all committed states, then compare one-row and prefix execution."""
    torch.cuda.set_device(rank)
    v = packet["values"]
    dense, pool = replay_native_rows(
        packet, 0, 4, v["packet_entry"], accepted=accepted
    )
    if (
        digest(dense) != digest(v["native_output"])
        or tuple(digest(state) for state in pool[1:]) != tuple(state_digests)
    ):
        raise ValueError("native output or committed state differs")
    for row in range(4):
        entry = v["packet_entry"] if row == 0 else pool[row]
        output, next_pool = replay_native_rows(packet, row, 1, entry)
        prefix, prefix_pool = replay_native_rows(packet, 0, row + 1, v["packet_entry"])
        if (
            digest(output[0]) != digest(dense[row])
            or digest(prefix) != digest(dense[:row + 1])
            or digest(next_pool[1]) != state_digests[row]
            or digest(prefix_pool[row + 1]) != state_digests[row]
        ):
            raise ValueError("isolated committed row or prefix differs")
    return dense, pool


def replay_segment(mtp, *, extra=(), manifest=None):
    from assess_qwen38_pos15_recurrent import raw_name

    """Check the authenticated adjacent GDN site packets under the same native runtime."""
    from assess_qwen38_gdn_segment_packet import grade

    results = grade(mtp, extra=extra, manifest=manifest) if extra else grade(mtp)
    for row in results:
        layer, rank = row["layer"], row["rank"]
        packet = torch.load(
            mtp / "capture/mtp" / raw_name("mtp", rank, layer),
            weights_only=True,
            map_location="cpu",
        )
        replay_verifier(packet, rank)
    return results


def replay(control, mtp, rank, layer=0):
    from assess_qwen38_pos15_recurrent import qualify, raw_name

    for mode, root in (("control", control), ("mtp", mtp)):
        qualify(root, mode, layer)

    def load(root, mode):
        return torch.load(
            root / "capture" / mode / raw_name(mode, rank, layer),
            weights_only=True,
            map_location="cpu",
        )

    t = load(control, "control")["values"]
    packet = load(mtp, "mtp")
    v = packet["values"]
    dense, pool = replay_verifier(packet, rank)

    def target(entry):
        initial = torch.stack([torch.zeros_like(entry), entry]).cuda()
        buf = torch.empty(
            (1, 1, 24, 128), device=initial.device, dtype=t["packed"].dtype
        )
        fused_recurrent_gated_delta_rule_packed_decode(
            mixed_qkv=t["packed"].cuda(),
            a=t["a"].cuda(),
            b=t["b"].cuda(),
            A_log=t["A_log"].cuda(),
            dt_bias=t["dt_bias"].cuda(),
            scale=128**-0.5,
            initial_state=initial,
            out=buf,
            ssm_state_indices=torch.ones(1, device=initial.device, dtype=torch.int32),
            use_qk_l2norm_in_kernel=True,
        )
        return buf.reshape(24, 128).cpu(), initial[1].cpu()

    so, ss = target(t["entry_state"])
    if digest(so) != digest(t["native_output"]) or digest(ss) != digest(
        t["next_state"]
    ):
        raise ValueError("serial native replay failed")
    left = torch.cat([v[key][1].flatten() for key in ("q", "k", "v")])
    if not torch.equal(t["packed"].flatten(), left) or any(
        not torch.equal(t[k].reshape(-1), v[k][1].reshape(-1)) for k in ("a", "b")
    ):
        raise ValueError("focal inputs differ")
    switched, state = target(v["entry_state"])
    return {
        "rank": rank,
        "layer": layer,
        "full_packet_and_prefix_exact": True,
        "serial_exact": True,
        "effective_entries_equal": digest(t["entry_state"]) == digest(v["entry_state"]),
        "serial_with_verifier_entry_output_matches_verifier": digest(switched)
        == digest(dense[1]),
        "serial_with_verifier_entry_next_matches_verifier": digest(state)
        == digest(pool[2]),
        "verifier_output_includes_fused_norm": packet["gated"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("control", type=Path)
    p.add_argument("mtp", type=Path)
    p.add_argument("rank", type=int, choices=(0, 1))
    p.add_argument("--layer", type=int, choices=(0, 1, 2, 4), default=0)
    a = p.parse_args()
    print(json.dumps(replay(a.control, a.mtp, a.rank, a.layer)))
