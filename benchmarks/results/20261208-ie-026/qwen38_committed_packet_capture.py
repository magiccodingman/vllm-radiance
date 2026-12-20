"""The accepted-three verifier band stores one real packet entry and post-state hashes."""


def band_site(prefix):
    f = ROLL.get()
    if f is None or f["role"] != "mtp" or f["packet"] != BAND_PACKET:
        return None
    if f["indices"] != BAND_SELECTED:
        raise ValueError("not a complete selected band")
    parts = prefix.split(".")
    if (
        len(parts) < 3
        or parts[-3] != "layers"
        or parts[-1] != "linear_attn"
        or int(parts[-2]) not in BAND_LAYERS
    ):
        raise ValueError("undeclared band descriptor")
    return f, int(parts[-2])


def band_before(prefix, storage, mixed, weight, bias, ssm, sidx, cu, accepted):
    hit = band_site(prefix)
    if hit is None:
        return
    from spec_state_boundary import logical_convolution_window, locate_state

    f, layer = hit
    slots = [int(i) for i in sidx.flatten().tolist()]
    if (
        tuple(sidx.shape) != (1, 4)
        or len(set(slots)) != 4
        or min(slots) <= 0
        or max(slots) >= min(len(ssm), len(storage))
        or cu.tolist() != [0, 4]
        or accepted.flatten().tolist() != [BAND_ACCEPTED]
        or tuple(ssm.shape[1:]) != (24, 128, 128)
        or ssm.dtype != torch.float32
        or tuple(storage.shape[1:]) != (5120, 6)
        or tuple(mixed.shape) != (4, 5120)
        or tuple(weight.shape) != (5120, 4)
        or bias is not None
        or any(x.dtype != torch.bfloat16 for x in (storage, mixed, weight))
        or "_band" in f
    ):
        raise ValueError("unbound packet entry")
    conv, read_slot, _, column = locate_state(0, [0, 4], [slots], accepted=[BAND_ACCEPTED])
    if column != BAND_ACCEPTED - 1 or (conv, read_slot) != (slots[0], slots[column]):
        raise ValueError("unexpected native read selection")

    def cp(t):
        return t.detach().to(device="cpu", copy=True).contiguous()

    h = logical_convolution_window(storage[conv], mixed[:0], 4, column, dim_first=True)
    f["_band"] = (
        layer,
        slots,
        dict(
            mixed=cp(mixed),
            history=cp(h),
            weight=cp(weight),
            storage_shape=tuple(storage.shape),
            storage_strides=tuple(storage.stride()),
            mixed_strides=tuple(mixed.stride()),
            packet_entry=cp(ssm[read_slot]),
        ),
    )


def band_after(prefix, q, k, v, a, b, al, dt, ssm, out, sidx, cu, accepted, fused):
    hit = band_site(prefix)
    if hit is None:
        return
    f, layer = hit
    saved, slots, vals = f.pop("_band")
    r = torch.distributed.get_rank()
    if (
        r != f["rank"]
        or torch.distributed.get_world_size() != 2
        or layer != saved
        or fused
        or tuple(sidx.shape) != (1, 4)
        or sidx[0].tolist() != slots
        or cu.tolist() != [0, 4]
        or accepted.flatten().tolist() != [BAND_ACCEPTED]
        or tuple(out.shape) != (4, 24, 128)
    ):
        raise ValueError("unstable packet or fused norm")
    for name, t in dict(
        q=q, k=k, v=v, a=a, b=b, A_log=al, dt_bias=dt, native_output=out
    ).items():
        vals[name] = t.detach().to(device="cpu", copy=True).contiguous()
    post = [digest(ssm[i]) for i in slots]
    size = sum(
        x.numel() * x.element_size() for x in vals.values() if torch.is_tensor(x)
    )
    if size > 2 * 1024**2 - 32768:
        raise ValueError("bounded packet allocation")
    path = Path(f"/ie026-capture/packet{BAND_PACKET[0]}-{BAND_PACKET[-1]}-layer{layer}-rank{r}.pt")
    with os.fdopen(
        os.open(path, os.O_WRONLY | os.O_EXCL | os.O_CREAT, 0o600), "wb"
    ) as sink:
        torch.save(
            dict(
                rank=r,
                layer=layer,
                packet=BAND_PACKET,
                accepted=BAND_ACCEPTED,
                cu=[0, 4],
                slots=slots,
                read_slot=slots[BAND_ACCEPTED - 1],
                conv_slot=slots[0],
                post=post,
                values=vals,
            ),
            sink,
        )
        if sink.tell() > 2 * 1024**2:
            raise ValueError("serialized packet too large")
