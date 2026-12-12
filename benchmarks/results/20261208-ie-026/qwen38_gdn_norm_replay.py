"""Replay a focal GDN gated norm with its loaded weights and a single-token shape."""


def observe_gdn_norm_replay(attention, seam, stack, digest, *, substitute=None, screen_fixed=False):
    if substitute is not None and (seam["role"], seam["rank"], seam["layer"], seam["position"], seam["packet"]) != (
        "mtp", 1, 38, 24, [21, 22, 23, 24]
    ):
        raise ValueError("unrecognized gated norm substitution witness")
    norm = attention.norm
    heads = attention.num_v_heads // attention.tp_size
    head_dim = attention.head_v_dim
    tokens = len(seam["packet"])
    start = seam["offset"] * heads
    focal = slice(start, start + heads)
    shape = (tokens * heads, head_dim)

    def replay(module, args, output):
        core, gate = args
        if (tuple(core.shape) != shape or tuple(gate.shape) != shape
                or tuple(output.shape) != shape or "norm_replay" in seam):
            raise ValueError("unexpected gated norm witness")
        focal_core = core[focal]
        focal_gate = gate[focal]
        # Call the loaded forward directly to avoid recursively invoking this hook.
        solo = module.forward(focal_core.clone(), focal_gate.clone())
        if tuple(solo.shape) != (heads, head_dim):
            raise ValueError("unexpected single-token gated norm output")
        seam["norm_replay"] = {
            "geometry": list(shape),
            "core_stride": list(core.stride()),
            "gate_stride": list(gate.stride()),
            "core": digest(focal_core),
            "gate": digest(focal_gate),
            "weight": digest(module.weight),
            "live": digest(output[focal]),
            "solo": digest(solo),
        }
        if screen_fixed:
            from fixed_gdn_norm import replay_fixed_norm_tile

            core_3d = core.reshape(tokens, heads, head_dim)
            gate_3d = gate.reshape(tokens, heads, head_dim)
            seam["norm_fixed_tiles"] = {
                str(tile): digest(replay_fixed_norm_tile(
                    module, core_3d, gate_3d, rows_per_block=tile, qwen38_probe=True,
                )[seam["offset"]])
                for tile in (1, 2, 4)
            }
        if substitute is None:
            return None
        if seam["norm_replay"] != substitute or substitute["solo"] == substitute["live"]:
            raise ValueError("gated norm substitution did not match the frozen witness")
        result = output.clone()
        result[focal].copy_(solo)
        seam["norm_substitution"] = digest(result[focal])
        return result

    stack.callback(norm.register_forward_hook(replay).remove)
