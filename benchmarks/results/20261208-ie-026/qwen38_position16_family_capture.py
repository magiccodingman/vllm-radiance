"""One private convolution row and compact state custody for a real verification packet."""


def family16_position(prefix):
    side = SIDE16.get()
    if side is None:
        return None
    if (side["role"], side["width"], side["index"]) != ("mtp", 4, 2):
        raise ValueError("not first verification packet")
    p = prefix.split(".")
    if len(p) < 3 or p[-3] != "layers" or p[-1] != "linear_attn":
        raise ValueError("unexpected model prefix")
    l = int(p[-2])
    if l not in FAMILY16:
        raise ValueError("outside verified GDN inventory")
    return side, l


def family16_before(prefix, storage, mixed, weight, bias, sidx, accepted, cu, state):
    site = family16_position(prefix)
    if site is None:
        return
    from spec_state_boundary import logical_convolution_window

    side, l = site
    slots = tuple(int(x) for x in sidx.reshape(-1).tolist())
    if (
        len(set(slots)) != 4
        or len(slots) != 4
        or min(slots) <= 0
        or max(slots) >= min(len(state), len(storage))
        or tuple(sidx.shape) != (1, 4)
        or accepted.reshape(-1).tolist() != [1]
        or cu.tolist() != [0, 4]
        or tuple(storage.shape[1:]) != (5120, 6)
        or tuple(mixed.shape) != (4, 5120)
        or tuple(weight.shape) != (5120, 4)
        or bias is not None
        or any(x.dtype != torch.bfloat16 for x in (weight, mixed, storage))
        or tuple(state.shape[1:]) != (24, 128, 128)
        or state.dtype != torch.float32
    ):
        raise ValueError("raw row descriptor")
    if "_family16" in side:
        raise ValueError("stale capture")
    hist = logical_convolution_window(
        storage[slots[0]], mixed[:2], 4, 0, dim_first=True
    )

    def cp(x):
        return x.detach().to(device="cpu", copy=True).contiguous()

    side["_family16"] = (
        l,
        slots,
        dict(
            current=cp(mixed[2]),
            history=cp(hist),
            weight=cp(weight),
            bias=None,
            storage_shape=tuple(storage.shape),
            storage_strides=tuple(storage.stride()),
            mixed_strides=tuple(mixed.stride()),
            accepted=1,
            verifier_offset=2,
        ),
        digest(state[slots[0]]),
    )


def family16_after(
    prefix, qs, ks, vs, a, b, A_log, dt_bias, state, output, sidx, fused
):
    site = family16_position(prefix)
    if site is None:
        return
    side, l = site
    before, slots, entry, pkt = side.pop("_family16")
    r = torch.distributed.get_rank()
    if (
        l != before
        or fused
        or r != side["rank"]
        or torch.distributed.get_world_size() != 2
        or tuple(sidx.reshape(-1).tolist()) != slots
        or tuple(output.shape) != (4, 24, 128)
    ):
        raise ValueError("wrong owner, fused gate or slot")
    # Authenticate full retained recurrence packet by digest, without storing another copy.
    digests = {
        k: digest(x)
        for k, x in dict(
            q=qs,
            k=ks,
            v=vs,
            a=a,
            b=b,
            A_log=A_log.float(),
            dt_bias=dt_bias.float(),
            native_output=output,
        ).items()
    }
    digests.update(
        packet_entry=pkt,
        entry_state=digest(state[slots[0]]),
        next_state=digest(state[slots[1]]),
    )
    focal = dict(
        qkv=[digest(x[2]) for x in (qs, ks, vs)],
        entry=digest(state[slots[1]]),
        next=digest(state[slots[2]]),
        core=digest(output[2]),
    )
    path = Path(f"/ie026-capture/pos16-conv-layer{l}-rank{r}.pt")
    with os.fdopen(
        os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb"
    ) as out:
        torch.save(
            dict(
                rank=r,
                layer=l,
                position=16,
                index=2,
                slots=slots,
                entry=entry,
                recurrence=digests,
                focal=focal,
            ),
            out,
        )
        if out.tell() > 128 * 1024:
            raise ValueError("single raw artifact too large")
