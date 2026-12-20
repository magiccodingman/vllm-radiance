"""Experimental TP1/TP2 IQ5R packed expert pair. Caller provides top-k IDs and weights."""

import ctypes as ct
import os

import torch
from iq5r_experts import pack_bank
from iqr_transport import Transport, torch_gather, torch_order
from protected import replace


class Routed:
    def __init__(
        self, plugin, adapter, host, f, weights, layer, ids, workers=1, cold=None, *, tp=1, rank=0
    ):
        self.plugin = ct.CDLL(plugin)
        self.lib = ct.CDLL(adapter)
        if tp not in (1, 2) or not 0 <= rank < tp:
            raise ValueError("unsupported expert partition or cold tier")
        if tp == 2 and cold and (os.getenv("IQR_STAGE") or list(ids) != list(range(256))):
            raise ValueError("TP2 host tier requires full ID tables and no TP1 staging")
        self.tp, self.rank = tp, rank
        self.fn = self.lib.routed if tp == 1 else self.lib.routed_tp2
        p = ct.c_void_p
        self.fn.argtypes = (
            [p] * 5 + [ct.c_int] * 4 + [ct.c_uint32] * 2 + [p, ct.c_int64]
        )
        self.fn.restype = ct.c_int64
        self.ops = (
            self.plugin.r4d_rad_had_quant_act_i8g,
            self.plugin.r4d_rad_moe_gemm_iqr,
            self.plugin.r4d_rad_moe_gemm_iqr_scratch,
        )
        self.count = len(ids)
        if not 2 <= self.count <= 256 or self.count % 2 or len(set(ids)) != self.count:
            raise ValueError("expected unique, even-sized expert set")
        self.route_mode = os.getenv("IQR_TRANSPORT", "torch")
        if self.route_mode not in ("torch", "scatter", "both", "lane4"):
            raise ValueError("unknown IQ5R transport")
        self.transport = Transport(self.plugin) if self.route_mode != "torch" else None
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.trace = None
        if os.getenv("IQR_CEILING") == "trace-ceiling":
            from tier import Trace

            self.trace = Trace(layer, self.device)
        self.limit = 96 if os.getenv("IQR_WIDE") == "1" else 32
        self.mover = None
        if cold and os.getenv("IQR_MIGRATE") in ("check", "on"):
            from tier import start_mover

            self.mover = start_mover(layer, cold, self.device, tp)
        self.layer = layer
        self.prefetch = None
        stages = [] if cold and os.getenv("IQR_STAGE") else None
        self.storage = []
        self.protected = {}
        self.tables = {}
        for k, kind in [(2048, "gate_up"), (512 // tp, "down")]:
            def build(kind=kind):
                return pack_bank(host, f, weights, layer, ids, kind, workers, tp=tp, rank=rank)

            cache = os.getenv("IQR_TP2_PACK_CACHE")
            if cache and tp == 2 and list(ids) == list(range(256)):
                from pack_cache import identity, cached_bank

                key = f"{identity(f, host._name)}-{layer}-{rank}-{kind}"
                tensors = cached_bank(cache, key, build)
                if layer == 0:
                    print("verified expert cache", key, flush=True)
            else:
                tensors = build()
            # Keep a valid dummy slot so parity tables stay indexed by expert
            # ID during graph replay. Replace its result before weighting.
            protected = {i for i, t in enumerate(tensors) if "bf16" in t}
            if k != 2048 and protected != set(self.protected):
                raise ValueError("mixed gate/down encodings")
            if len(protected) == self.count:
                raise ValueError("no IQ5R experts in selection")
            dummy = next(t for t in tensors if "bf16" not in t)
            for i in sorted(protected):
                self.protected.setdefault(i, []).append(
                    tensors[i]["bf16"].to(self.device)
                )
                tensors[i] = dummy
            if self.trace:
                from tier import ledger

                ledger(layer, tensors, protected)
            types = []
            banks = []
            for name in ("weight", "scale"):
                dtype, first = tensors[0][name]
                if any(
                    t[name][0] != dtype or t[name][1].shape != first.shape
                    for t in tensors
                ):
                    raise ValueError("incompatible packed layouts")
                types.append(dtype)
                rows = [t[name][1] for t in tensors]
                if cold and name == "weight":
                    from tier import split_bank

                    banks.append(
                        split_bank(
                            rows,
                            cold,
                            protected,
                            self.device,
                            self.storage,
                            self.mover,
                            stages,
                        )
                    )
                    continue
                bank = torch.stack(rows).to(self.device)
                self.storage.append(bank)
                banks.append([row.data_ptr() for row in bank])
            tables = [
                torch.tensor(b[q::2], device=self.device, dtype=torch.int64)
                for q in range(2)
                for b in banks
            ]
            self.tables[k] = (types, tables)

        if stages is not None:
            from staging import pool

            pool.add(layer, stages)
            self.prefetch = pool

        self.sparse = True
        if self.protected:
            self.keys = torch.tensor(
                list(self.protected), device=self.device, dtype=torch.int32
            )
            self.bf_banks = [
                torch.stack(group)
                for group in zip(*self.protected.values(), strict=True)
            ]
            for j, i in enumerate(self.protected):
                self.protected[i] = [bank[j] for bank in self.bf_banks]

    def _project(self, x, order, offsets, top, staged):
        m, k = x.shape
        types, tables = self.tables[k]
        if staged is not None:
            even, odd = staged[k]
            tables = [even, tables[1], odd, tables[3]]
        y = x.new_empty((order.numel(), 1024 // self.tp if k == 2048 else 2048))
        q = torch.empty_like(x, dtype=torch.int8)
        scales = x.new_empty((m, k // 128), dtype=torch.float32)
        tensors = [q, scales, *tables[:2], order, offsets, *tables[2:], y, x]
        ptrs = (ct.c_void_p * 10)(*(t.data_ptr() for t in tensors))
        args = (
            *self.ops,
            torch.cuda.current_stream().cuda_stream,
            ptrs,
            m,
            k,
            self.count,
            top,
            *types,
        )
        need = self.fn(*args, None, -1)
        if not 0 <= need <= 64 * 1024**2:
            raise ValueError(("scratch", need))
        work = x.new_empty(need, dtype=torch.uint8)
        rc = self.fn(*args, work.data_ptr(), need)
        if rc:
            raise RuntimeError(("IQ5R kernel", k, rc))
        if self.protected and self.sparse:
            replace(
                x,
                self.bf_banks[int(k != 2048)],
                y,
                offsets,
                order,
                self.keys,
                top,
                k != 2048,
            )
        return y

    def __call__(self, x, ids, probs):
        if (
            x.ndim != 2
            or x.shape[1] != 2048
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
        ):
            raise ValueError("expected contiguous BF16 [M,2048]")
        if (
            ids.ndim != 2
            or probs.shape != ids.shape
            or ids.size(0) != x.size(0)
            or not 1 <= ids.size(1) <= 8
            or not 0 < ids.numel() <= 65536
            or ids.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("invalid IQ5R routes")
        if (
            any(a.device != self.device for a in (x, ids, probs))
            or torch.cuda.current_device() != self.device.index
        ):
            raise ValueError("route device mismatch")
        if self.trace:
            self.trace.record(ids)
        native = self.transport is not None and self.count == 256 and ids.size(1) == 8
        if self.route_mode == "lane4" and x.size(0) > self.limit:
            native = False
        if native:
            order, offsets, inv = self.transport.order(ids)
        else:
            order, offsets = torch_order(ids, self.count)
        if self.mover and x.size(0) <= self.limit:
            self.mover.update(offsets, self.tables)
        staged = None
        if self.prefetch and x.size(0) >= 512:
            staged = self.prefetch.take(self.layer)
        gate, up = self._project(x, order, offsets, ids.size(1), staged).chunk(2, -1)
        hidden = torch.nn.functional.silu(gate) * up
        down = self._project(hidden, order, offsets, 1, staged)
        if self.sparse:
            if native and self.route_mode == "lane4":
                from gather8 import combine8

                return combine8(down, inv, probs)
            if native and self.route_mode == "both":
                return self.transport.gather(down, inv, probs)
            return torch_gather(down, order, probs)
        result = torch.empty_like(down).index_copy_(0, order.long(), down)
        result = result.view(*ids.shape, -1)
        for i, (w13, w2) in self.protected.items():
            g, u = torch.nn.functional.linear(x, w13).chunk(2, -1)
            y = torch.nn.functional.linear(torch.nn.functional.silu(g) * u, w2)
            result = torch.where((ids == i).unsqueeze(-1), y.unsqueeze(1), result)
        return (result.float() * probs.float().unsqueeze(-1)).sum(1).to(x.dtype)
