"""One-word, guarded causal diagnostic for the verified M20 HC witness."""

import json
from pathlib import Path

from replay_qwen4_hc_projection import digest, load_activations


class WordControl:
    def __init__(self, root, device, rank, action):
        import torch

        if action not in ("noop", "substitute", "exact"):
            raise ValueError("unknown HC word diagnostic action")
        root = Path(root)
        manifest = json.loads((root / "word-replay.json").read_text())
        row, = [record for record in manifest if record["rank"] == rank]
        if not all(row["serving"].values()):
            raise ValueError("HC word control requires both reproduced stock references")
        captured = load_activations(root, rank)
        x, y = captured["hc-normalized"][0], captured["hc-down"][0]
        word = row["witness"]
        index = word["index"]
        if not 0 <= index < y.numel() or word["padded_bits"] == word["eager_bits"]:
            raise ValueError("invalid HC mismatch descriptor")
        stock = int(y.view(torch.int16)[index]) & 0xffff
        if (stock != word["padded_bits"] or digest(x) != row["normalized_sha256"]
                or digest(y) != row["rows"]["20-graph"]["down_sha256"]):
            raise ValueError("HC word control drifted from the frozen witness")
        replacement = y.clone()
        replacement.view(torch.int16)[index] = signed_int16(word["eager_bits"])
        if digest(replacement) != row["rows"]["1-eager"]["down_sha256"]:
            raise ValueError("one-word replacement does not reconstruct the frozen M1 row")
        self.index = index
        self.expected = x.to(device)
        self.stock = y.to(device)
        self.value = (replacement if action == "substitute" else y)[index].to(device)
        self.armed = torch.zeros((), dtype=torch.bool, device=device)
        self.applied = torch.zeros_like(self.armed)
        self.exact_plan = None
        if action == "exact":
            from bf16_experimental_backend import PreparedProjection
            from qwen_r9700_lab.bf16_backend_contract import Arithmetic, Descriptor
            from replay_qwen4_hc_projection import load_weight

            packed, hashes = load_weight(Path("/model"))
            if hashes != row["checkpoint"]:
                raise ValueError("owned exact HC checkpoint changed")
            self.exact_plan = PreparedProjection(Descriptor(Arithmetic.EXACT_TILED, 256, 8192),
                                                 packed[:256].to(device), 1)
            self.exact_expected = replacement.to(device)
            if digest(self.exact_plan.run(self.expected[None])) != row["rows"]["1-eager"]["down_sha256"]:
                raise ValueError("owned exact HC arithmetic disagrees with the frozen replacement")

    def update(self, normalized, down):
        import torch

        if normalized.shape != (20, 8192) or down.shape != (20, 256):
            return
        # Compare byte-level BF16 words on device so this runs inside the same graph.
        matched = (normalized[0].view(torch.int16) == self.expected.view(torch.int16)).all()
        matched &= (down[0].view(torch.int16) == self.stock.view(torch.int16)).all()
        if self.exact_plan is not None:
            exact = self.exact_plan.run(normalized[:1])[0]
            matched &= (exact.view(torch.int16) == self.exact_expected.view(torch.int16)).all()
            self.applied.copy_(self.armed & matched)
            down[0].copy_(torch.where(self.applied, exact, down[0]))
            return
        self.applied.copy_(self.armed & matched)
        target = down[0, self.index]
        target.copy_(torch.where(self.applied, self.value, target))


def signed_int16(bits):
    if not 0 <= bits <= 0xffff:
        raise ValueError("invalid BF16 word")
    return bits if bits < 0x8000 else bits - 0x10000
