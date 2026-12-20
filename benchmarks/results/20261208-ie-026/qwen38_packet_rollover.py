"""Hash-only marked packet observer, independent of ACTIVE and SIDE16."""

ROLL = ContextVar("ie026_rollover", default=None)
ROLL_WINDOW = (17, 20)


def roll0(prefix):
    if prefix.split(".")[-3:] == ["layers", "0", "linear_attn"]:
        return ROLL.get()
    return None


def roll_rows(prefix, site, values):
    f = roll0(prefix)
    if f is None:
        return
    if site in f["rows"]:
        raise ValueError("duplicate layer-zero boundary")
    f["rows"][site] = [
        None if v is None else [digest(v[i]) for i in f["indices"]] for v in values
    ]


def roll_state(prefix, state, sidx, accepted, cu, phase):
    f = roll0(prefix)
    if f is None:
        return
    from spec_state_boundary import locate_state

    slots = [int(x) for x in sidx.reshape(-1).tolist()]
    n = len(f["packet"])
    if not (
        len(slots) == len(set(slots)) == n
        and 0 < min(slots) <= max(slots) < len(state)
        and tuple(state.shape[1:]) == (24, 128, 128)
        and state.dtype == torch.float32
        and cu == [0, n]
    ):
        raise ValueError("unbound native slots")
    if not 1 <= accepted <= n:
        raise ValueError("invalid accepted count")
    conv, entry, _, column = locate_state(0, cu, [slots], accepted=[accepted])
    v = dict(
        slots=slots,
        accepted=accepted,
        cu=cu,
        read_slot=entry,
        read_column=column,
        conv_slot=conv,
        digests=[digest(state[slot]) for slot in slots],
    )
    if phase in f["state"]:
        raise ValueError("duplicate state observation")
    f["state"][phase] = v


def roll_history(prefix, storage, mixed, weight, bias, slot, accepted, start, stop):
    f = roll0(prefix)
    if f is None:
        return
    from spec_state_boundary import logical_convolution_window

    if (
        bias is not None
        or (start, stop) != (0, len(f["packet"]))
        or not 0 < slot < len(storage)
        or not 1 <= accepted <= stop
        or storage.shape[-1] != (3 if stop == 1 else 6)
        or tuple(weight.shape) != (5120, 4)
        or "conv" in f
    ):
        raise ValueError("unbound conv history")
    f["conv"] = dict(
        slot=slot,
        accepted=accepted,
        weight=digest(weight),
        current=[digest(mixed[i]) for i in f["indices"]],
        history=[
            digest(
                logical_convolution_window(
                    storage[slot], mixed[:i], 4, accepted - 1, dim_first=True
                )
            )
            for i in f["indices"]
        ],
    )


@contextmanager
def observe_roll(runner, scheduler, positions, selected, inputs_embeds, role):
    folder = Path("/ie026-capture")
    if (
        not (folder / "position15-enabled").is_file()
        or (role == "control" and not (folder / "layer2-joint").is_file())
        or not any(REQUEST.fullmatch(x) for x in scheduler.num_scheduled_tokens)
    ):
        yield
        return
    local = selected.tolist()
    axes = positions.reshape(-1, positions.shape[-1])[:, local].tolist()
    packet = axes[0]
    start, end = ROLL_WINDOW
    indices = [i for i, p in enumerate(packet) if start - 1 <= p <= end + 1]
    if not indices:
        yield
        return
    n = 1 if role == "control" else 4
    if (
        len(scheduler.num_scheduled_tokens) != 1
        or list(scheduler.num_scheduled_tokens.values()) != [n]
        or local != list(range(n))
        or packet != list(range(packet[0], packet[0] + n))
        or any(row != packet for row in axes)
        or torch.distributed.get_world_size() != 2
        or torch.cuda.is_current_stream_capturing()
    ):
        raise ValueError("unbound marked scheduler step")
    from ie026_native_layers import fingerprints, LAYER

    rank = torch.distributed.get_rank()
    f = dict(
        role=role,
        rank=rank,
        packet=packet,
        indices=indices,
        embedding=fingerprints(inputs_embeds, indices),
        layers={},
        rows={},
        state={},
    )
    token = ROLL.set(f)
    try:
        with ExitStack() as stack:

            def hk(i):
                def hook(_m, _a, out):
                    if i in f["layers"]:
                        raise ValueError("duplicate layer")
                    f["layers"][i] = fingerprints(out, indices)

                return hook

            for name, module in runner.model.named_modules():
                match = LAYER.search(name)
                if match and "DecoderLayer" in type(module).__name__:
                    stack.callback(
                        module.register_forward_hook(hk(int(match[1]))).remove
                    )
            yield
        if (
            set(f["layers"]) != set(range(64))
            or set(f["state"]) != {"pre", "post"}
            or "conv" not in f
            or not {"convolution_split", "input", "qkvz", "ba", "core"}.issubset(
                f["rows"]
            )
        ):
            raise ValueError("incomplete packet boundaries")
        path = folder / f"rollover-rank{rank}.jsonl"
        payload = json.dumps(f) + "\n"
        if len(payload) > 192 * 1024 or (
            path.exists() and path.stat().st_size + len(payload) > 2 * 1024**2
        ):
            raise ValueError("side stream bound")
        with os.fdopen(
            os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600), "a"
        ) as out:
            out.write(payload)
    finally:
        ROLL.reset(token)
