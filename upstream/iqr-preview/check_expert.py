"""CPU-only geometry and representation check against actual expert pairs."""

import sys
from pathlib import Path

import torch
from iq5r_experts import expert
from radiance_iqr import index, inventory

torch.set_num_threads(2)
with Path(sys.argv[1]).open("rb") as f:
    weights = index(f)
    print(inventory(weights))
    for layer, idx in [(0, 0), (22, 107), (39, 255)]:

        def load(tp, rank, layer=layer, idx=idx):
            return expert(weights, f, layer, idx, tp, rank)

        whole = load(1, 0)
        left, right = load(2, 0), load(2, 1)
        for key, ref in whole.items():
            a, b = left[key], right[key]
            if key == "w13_weight":
                g1, u1 = a.chunk(2)
                g2, u2 = b.chunk(2)
                combined = torch.cat((g1, g2, u1, u2))
            else:
                combined = torch.cat((a, b), dim=1)
            if not torch.isfinite(ref).all() or not torch.equal(ref, combined):
                raise ValueError((layer, idx, key))
        print("TP reconstruction passed", layer, idx)
    from iq5r_experts import layout_tile, packed_shard

    for kind in ("gate_up", "down"):
        w = weights["blk.0.ffn_" + kind + "_exps.0.weight"]
        full = packed_shard(w, f, kind, 1, 0)
        for rank in range(2):
            partial = packed_shard(w, f, kind, 2, rank)
            for key, t in full.items():
                expect = t
                if kind == "gate_up" and key in ("codes", "scale"):
                    expect = torch.cat([x.chunk(2)[rank] for x in t.chunk(2)])
                if kind == "down" and key in ("codes", "col"):
                    expect = t.chunk(2, dim=-1)[rank]
                if not torch.equal(expect, partial[key]):
                    raise ValueError((kind, key, rank))
            tile = partial["codes"][:16, :80]
            packed = layout_tile(tile)
            ref = 0
            for col in range(128):
                for row in range(16):
                    value = (
                        int.from_bytes(bytes(tile[row].tolist()), "little") >> (5 * col)
                        & 31
                    )
                    ref |= value << (5 * (16 * col + 15 - row))
            if bytes(packed.tolist()) != ref.to_bytes(1280, "little"):
                raise ValueError("trellis tile mismatch")
    print("Packed rank planes and lane order passed")

    if len(sys.argv) == 3:
        import ctypes as ct

        from iq5r_experts import decode

        native = ct.CDLL(sys.argv[2]).decode_run
        native.argtypes = [
            ct.c_void_p,
            ct.c_size_t,
            ct.POINTER(ct.c_void_p),
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_void_p,
        ]
        # Exact descriptor offsets authenticated by the pinned RAD directory.
        f.seek(8450240 + 7 * 568)
        enc = f.read(568)
        for kind in ("gate_up", "down"):
            w = weights[f"blk.0.ffn_{kind}_exps.0.weight"]
            n, k = w.shape
            data = [ct.create_string_buffer(w.read(f, i)) for i in range(5)]
            ptrs = (ct.c_void_p * 5)(*(ct.addressof(buf) for buf in data))
            actual = decode(w, f)
            ref = torch.empty((128, k), dtype=torch.float32)
            for start in (0, n - 128):
                rc = native(enc, len(enc), ptrs, n, k, start, ref.data_ptr())
                if rc:
                    raise RuntimeError(("libquant rejected", rc))
                delta = (actual[start : start + 128] - ref).abs()
                print(
                    kind,
                    start,
                    "mismatches",
                    delta.count_nonzero().item(),
                    "max",
                    delta.max().item(),
                )
                if delta.count_nonzero():
                    raise ValueError("native decode mismatch")

        from iq5r_experts import pack_native

        lib = ct.CDLL(sys.argv[2])
        for kind in ("gate_up", "down"):
            for tp, rank in ((1, 0), (2, 0), (2, 1)):
                native_layout = pack_native(lib, f, weights, 0, 0, kind, tp, rank)
                packed_codes = packed_shard(
                    weights[f"blk.0.ffn_{kind}_exps.0.weight"], f, kind, tp, rank
                )["codes"]
                expected = layout_tile(packed_codes[:16, :80])
                if not torch.equal(native_layout["weight"][1][:1280], expected):
                    raise ValueError("native lane mismatch")
                print(
                    kind,
                    tp,
                    rank,
                    {k: (d, t.numel()) for k, (d, t) in native_layout.items()},
                )
        if "bf16" not in pack_native(lib, f, weights, 22, 107, "down", 1, 0):
            raise ValueError("protected expert lost")

    from iq5r_experts import draft_rows
    from radiance_iqr import draft_config, ple_rows

    print(draft_config(f))
    table = weights["blk.1.ple_ngram.weight"]
    rows, scale = ple_rows(f, table, [0, 160003583, 1, 0])
    if rows[0] != rows[-1] or scale != 0.005126953125:
        raise ValueError("Engram placement")
    print("Engram first, last, adjacent and duplicate reads passed")
    for name in (
        "dflash.fc.weight",
        "dflash.draft_head.weight",
        "dflash.blk.4.ffn_gate_up.weight",
    ):
        w = weights[name]
        for i in (0, w.shape[0] - 1):
            row = draft_rows(f, w, i, 1)
            if not torch.isfinite(row).all() or row.shape != (1, w.shape[1]):
                raise ValueError((name, i))
    print("Draft boundary reads finite")
