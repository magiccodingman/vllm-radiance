"""Replay serial and R4D recurrence with the same authenticated starting state."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch


def digest(value):
    return sha256(value.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def stats(result, expected):
    if result.shape != expected.shape or result.dtype != expected.dtype:
        raise ValueError("recurrence replay returned a different layout")
    a, b = (x.detach().contiguous().cpu() for x in (result, expected))
    delta = a.double() - b.double()
    if not bool(torch.isfinite(delta).all()):
        raise ValueError("nonfinite recurrence results")
    return dict(exact=digest(a) == digest(b), max_abs=float(delta.abs().max()),
                relative_l2=float(delta.norm() / b.double().norm().clamp_min(1e-18)))


def reference(entry, heads, groups, *, rounded_beta):
    q, k, v = entry["packed"][0].double().split((groups*128, groups*128, heads*128))
    q, k = (value.reshape(groups, 128).repeat_interleave(heads // groups, dim=0)
            for value in (q, k))
    q, k = (value / (value.square().sum(dim=1, keepdim=True) + 1e-6).sqrt()
            for value in (q, k))
    v = v.reshape(heads, 128)
    gain = torch.sigmoid(entry["b"][0].double())
    if rounded_beta:
        gain = gain.to(entry["b"].dtype).double()
    x = entry["a"][0].double() + entry["dt_bias"].double()
    decay = (-entry["A_log"].double().exp() * torch.nn.functional.softplus(x, threshold=20)).exp()
    state = entry["entry_state"].double() * decay[:, None, None]
    error = (v - (state * k[:, None, :]).sum(dim=-1)) * gain[:, None]
    state = state + error[:, :, None] * k[:, None, :]
    out = (state * q[:, None, :]).sum(dim=-1) * 128**-0.5
    return out.to(entry["native_output"].dtype), state.to(entry["entry_state"].dtype)


def replay(entry, verifier_expected, *, unrounded=False, verifier_state_expected=None):
    from radiance_gdn import recurrent_update
    from vllm.third_party.flash_linear_attention.ops import fused_recurrent_gated_delta_rule_packed_decode

    packed, a, b, A, dt = (entry[key].cuda() for key in ("packed", "a", "b", "A_log", "dt_bias"))
    initial = entry["entry_state"].cuda()
    heads = a.shape[-1]
    groups = (packed.shape[-1] // 128 - heads) // 2
    if (packed.shape != (1, 5120) or a.shape != (1, heads) or b.shape != a.shape
            or initial.shape != (heads, 128, 128) or heads % groups):
        raise ValueError("unsupported live recurrence descriptor")
    shape = (heads, 128)
    native = torch.empty((1, 1, *shape), device=packed.device, dtype=packed.dtype)
    state = torch.stack((torch.zeros_like(initial), initial))
    slot = torch.tensor([1], device=packed.device, dtype=torch.int32)
    fused_recurrent_gated_delta_rule_packed_decode(
        mixed_qkv=packed, a=a, b=b, A_log=A, dt_bias=dt, scale=128**-0.5,
        initial_state=state, out=native, ssm_state_indices=slot,
        use_qk_l2norm_in_kernel=True,
    )
    native_out = stats(native, entry["native_output"])
    native_state = stats(state[1], entry["next_state"])
    if not unrounded and (not native_out["exact"] or not native_state["exact"]):
        raise ValueError("native recurrence failed to reproduce the serving output or next state")
    results = {}
    retained = {}
    for width in (1, 4):
        q, k, v = packed.split((groups * 128, groups * 128, heads * 128), dim=1)
        q, k, v = (x.reshape(1, -1, 128).repeat(width, 1, 1).contiguous() for x in (q, k, v))
        pool = torch.zeros((width + 1, *initial.shape), dtype=initial.dtype, device=packed.device)
        pool[1].copy_(initial)
        out = torch.empty((width, *shape), device=packed.device, dtype=packed.dtype)
        slots = torch.arange(1, width + 1, device=packed.device, dtype=torch.int32)[None]
        starts = torch.tensor([0, width], device=packed.device, dtype=torch.int32)
        accepted = torch.ones(1, device=packed.device, dtype=torch.int32)
        recurrent_update(q, k, v, a.repeat(width, 1), b.repeat(width, 1),
                         A.float().contiguous(), dt.float().contiguous(),
                         pool, out, starts, slots, accepted, 1, heads, groups, 128**-0.5)
        retained[width] = (out[0].clone(), pool[1].clone())
        results[width] = {
            "verifier_output_exact": digest(out[0]) == verifier_expected,
            **({"verifier_state_exact": digest(pool[1]) == verifier_state_expected}
               if verifier_state_expected is not None else {}),
            "output_vs_native": stats(out[0], native[0, 0]),
            "state_vs_native": stats(pool[1], state[1]),
        }
    comparisons = {}
    for rounded in (True, False):
        out, final = reference(entry, heads, groups, rounded_beta=rounded)
        comparisons["rounded_beta" if rounded else "unrounded_beta"] = {
            "serial_output": stats(native[0, 0], out),
            "serial_state": stats(state[1], final),
            "r4d_output": stats(retained[4][0], out),
            "r4d_state": stats(retained[4][1], final),
        }
    native_replay = {"output": native_out, "state": native_state}
    if unrounded:
        native_replay["verifier_output_exact"] = digest(native[0, 0]) == verifier_expected
        if verifier_state_expected is not None:
            native_replay["verifier_state_exact"] = digest(state[1]) == verifier_state_expected
    return {"unrounded_packed_candidate": unrounded, "fp64": comparisons, "serial_replay": native_replay,
            "r4d": results,
            "r4d_width_output": stats(retained[1][0], retained[4][0]),
            "r4d_width_state": stats(retained[1][1], retained[4][1])}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("rank", type=int, choices=(0, 1))
    p.add_argument("entry_digest")
    p.add_argument("verifier_digest")
    p.add_argument("--unrounded", action="store_true")
    p.add_argument("--expected-r4d-state")
    p.add_argument("--expected-packed")
    args = p.parse_args()
    path = args.capture / f"recurrent-rank{args.rank}.pt"
    info = path.stat()
    if info.st_mode & 0o077 or not 0 < info.st_size <= 8 * 1024**2 + 64 * 1024:
        raise ValueError("recurrence capture is outside its privacy or size bounds")
    entry = torch.load(path, map_location="cpu", weights_only=True)
    if digest(entry["entry_state"]) != args.entry_digest:
        raise ValueError("recurrence state changed since the live receipt")
    if args.expected_packed is not None and digest(entry["packed"]) != args.expected_packed:
        raise ValueError("packed recurrence input changed since the live receipt")
    torch.cuda.set_device(args.rank)
    print(json.dumps(dict(rank=args.rank, result=replay(entry, args.verifier_digest, unrounded=args.unrounded,
                                                   verifier_state_expected=args.expected_r4d_state)),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
