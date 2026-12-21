"""Long, eager IQ5R prefill. Fixed double buffers, single in-process TP1 worker."""

import torch


class Prefetch:
    def __init__(self):
        self.layers = {}
        self.stream = None
        self.ready = {}
        self.total = 0
        self.calls = 0
        self.hits = 0

    def add(self, layer, banks):
        if layer in self.layers or self.stream is not None:
            raise RuntimeError("staging registry already active")
        if len(banks) != 2:
            raise ValueError("need both projections")
        self.layers[layer] = banks

    def prepare(self):
        if not self.layers:
            return
        self.stream = torch.cuda.Stream()
        n = max(
            sum(host.nbytes for host, _, _ in pair) for pair in self.layers.values()
        )
        self.slots = torch.empty((2, n), dtype=torch.uint8, device="cuda")
        self.tables = {}
        self.targets = {}
        for layer, banks in self.layers.items():
            pos = 0
            self.tables[layer] = {}
            self.targets[layer] = []
            for k, (host, ids, base) in zip((2048, 512), banks, strict=True):
                assert host.is_pinned() and host.is_contiguous()
                target = self.slots[layer % 2, pos : pos + host.nbytes].view_as(host)
                pos += host.nbytes
                self.targets[layer].append((target, host))
                pointers = list(base)
                for i, row in zip(ids, target, strict=True):
                    pointers[i] = row.data_ptr()
                self.tables[layer][k] = [
                    torch.tensor(pointers[q::2], dtype=torch.int64, device="cuda")
                    for q in range(2)
                ]
        print("IQBUFFERS", self.slots.nbytes, flush=True)

    def send(self, layer):
        # The single producer cannot overwrite either slot before its last use.
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for dst, src in self.targets[layer]:
                dst.copy_(src, non_blocking=True)
                self.total += src.nbytes
            self.ready[layer % 2] = (layer, self.stream.record_event())

    def take(self, layer):
        if self.stream is None or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("prefill staging requires prepared eager TP1")
        self.calls += 1
        if self.ready.get(layer % 2, (None,))[0] != layer:
            self.send(layer)
        else:
            self.hits += 1
        _, event = self.ready.pop(layer % 2)
        torch.cuda.current_stream().wait_event(event)
        if layer + 1 in self.targets:
            self.send(layer + 1)
        return self.tables[layer]


pool = Prefetch()
