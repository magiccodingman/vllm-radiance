"""Align state-producer observations by request, logical extent and stage."""

from .diagnostic_contract import DiagnosticError, require_sha
from .natural_telemetry import exact_native_id


def align_producer_rows(left, right, left_id, right_id, layer):
    def indexed(rows, external):
        result = {}
        for row in rows:
            if row.get("layer") != layer or not exact_native_id(row["request"], external):
                continue
            key = row["stage"], row["first_position"], row["position"], row["tokens"]
            if key in result or key[2] - key[1] + 1 != key[3] or row["slot"] <= 0:
                raise DiagnosticError("ambiguous or invalid state-producer observation")
            result[key] = row
        if not result:
            raise DiagnosticError("missing request-bound state-producer observation")
        return result

    a, b = indexed(left, left_id), indexed(right, right_id)
    if a.keys() != b.keys():
        raise DiagnosticError("state-producer logical intervals or stages differ")
    output = []
    for key, x in a.items():
        y = b[key]
        fields = {"state_sha256", "full_operand_sha256", "tail_operand_sha256"}
        if fields.intersection(x) != fields.intersection(y):
            raise DiagnosticError("state-producer operand coverage differs")
        if x["token"] != y["token"]:
            raise DiagnosticError("state-producer terminal tokens differ")
        output.append({
            "stage": key[0], "first_position": key[1], "position": key[2],
            "tokens": key[3], "compared": {name: x[name] == y[name] for name in sorted(fields.intersection(x))},
        })
    return output



def compare_tensor_fingerprints(left, right, *, required):
    """Compare matched tensor observations while keeping absent evidence explicit."""
    required = frozenset(required)
    if (not required or not isinstance(left, dict) or not isinstance(right, dict)
            or left.keys() != right.keys() or not required <= left.keys()):
        raise DiagnosticError("state tensor coverage differs or is incomplete")
    results = {}
    for name in sorted(left):
        a, b = left[name], right[name]
        if (not isinstance(a, dict) or not isinstance(b, dict)
                or any(not isinstance(v.get("shape"), (list, tuple)) or not v["shape"]
                       or any(type(n) is not int or n <= 0 for n in v["shape"])
                       or not isinstance(v.get("dtype"), str) or not v["dtype"] for v in (a,b))
                or tuple(a["shape"]) != tuple(b["shape"]) or a["dtype"] != b["dtype"]):
            raise DiagnosticError("state tensor descriptor differs or is invalid")
        original = require_sha(a.get("sha256"))
        candidate = require_sha(b.get("sha256"))
        results[name] = dict(equal=original == candidate, stock_sha256=original,
                             candidate_sha256=candidate, shape=list(a["shape"]), dtype=a["dtype"])
    return results


def compare_cache_hit_state(stock, candidate, *, required):
    """Compare matched cache hits with independently captured write/read receipts.

    Keys identify (rank, layer, state kind). Each receipt supplies the allocator
    lifetime, logical prefix, and a fingerprint at the actual write or read.
    Physical block numbers may differ between arms, but must bind within an arm.
    """
    required = frozenset(required)
    if not required or set(stock) != required or set(candidate) != required:
        raise DiagnosticError("cache state coverage differs or is incomplete")

    def bound(arm, key):
        write, read, expected = arm[key]
        if write.version != expected or read.version != expected:
            raise DiagnosticError("cache state lifetime or logical prefix mismatch")
        if (expected.lifetime.rank, write.layer, expected.kind) != key or read.layer != write.layer:
            raise DiagnosticError("cache state rank, layer or kind mismatch")
        compared = compare_tensor_fingerprints(
            write.tensors, read.tensors, required={expected.kind},
        )
        if not all(value["equal"] for value in compared.values()):
            raise DiagnosticError("cache contents differ between write and read")
        return expected, read.tensors

    output = {}
    for key in sorted(required):
        x, a = bound(stock, key)
        y, b = bound(candidate, key)
        if (x.lifetime.image, x.lifetime.checkpoint, x.history, x.position, x.accepted_offset) != (
            y.lifetime.image, y.lifetime.checkpoint, y.history, y.position, y.accepted_offset
        ):
            raise DiagnosticError("cache hit comparisons have different model or prefix identities")
        output[key] = compare_tensor_fingerprints(a, b, required={x.kind})
    return output
