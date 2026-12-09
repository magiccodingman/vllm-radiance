"""Take one bounded host snapshot while preserving per-tensor QSA seals."""

from hashlib import sha256

# QSA's sealed descriptor is bounded to a single owned context span.
MAX_SNAPSHOT_BYTES = 16 * 1024**2


def bundle_fingerprints(entries):
    """Hash ordered BF16 tensors with the original row or whole-tensor convention."""
    import torch

    tensors = tuple((key, tensor.detach(), rowwise) for key, tensor, rowwise in entries)
    if not tensors or any(
        tensor.dtype != torch.bfloat16 or (rowwise and tensor.ndim != 2)
        for _, tensor, rowwise in tensors
    ):
        raise ValueError("QSA seal snapshot requires BF16 input and two-dimensional row seals")
    if sum(tensor.numel() * tensor.element_size() for _, tensor, _ in tensors) > MAX_SNAPSHOT_BYTES:
        raise ValueError("QSA seal snapshot exceeds its allocation bound")
    if len({key for key, _, _ in tensors}) != len(tensors):
        raise ValueError("duplicate QSA seal snapshot key")
    merged = torch.cat([tensor.reshape(-1) for _, tensor, _ in tensors]).cpu().view(torch.uint8).numpy()
    outputs = {}
    offset = 0
    for key, tensor, rowwise in tensors:
        size = tensor.numel() * tensor.element_size()
        data = merged[offset:offset + size]
        offset += size
        if rowwise:
            row_bytes = tensor.shape[1] * tensor.element_size()
            data = "".join(sha256(row).hexdigest() for row in data.reshape(-1, row_bytes)).encode("ascii")
        outputs[key] = sha256(data).hexdigest()
    return outputs
