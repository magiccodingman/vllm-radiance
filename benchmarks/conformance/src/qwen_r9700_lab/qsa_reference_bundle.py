"""Verified descriptor and owned reference fingerprints for guarded QSA diagnostics."""

from hashlib import sha256
import json
from pathlib import Path

from .diagnostic_contract import require_sha
from .projection_ownership import projection_owner, sealed_prefill_bounds

FAMILY = "qwen4-replicated-bf16-index-qk"
LAYERS = (7, 11, 15, 19, 23, 27, 31, 35, 39)
PLACEMENT = {"2846": 1422, "2853": 0}
PEER_GEOMETRY_PLACEMENT = {"2718": 1294, "2725": 1301}
SPAN = 1424


def encode(bundle):
    return (json.dumps(bundle, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")


def validate(bundle):
    if (set(bundle) != {"version", "descriptor", "image", "sites"} or bundle["version"] not in (1, 2)
            or bundle["descriptor"] != FAMILY):
        raise ValueError("unsupported QSA reference bundle descriptor")
    placement = PLACEMENT if bundle["version"] == 1 else PEER_GEOMETRY_PLACEMENT
    image = bundle["image"]
    if not image.startswith("sha256:"):
        raise ValueError("reference bundle requires an immutable image ID")
    require_sha(image.removeprefix("sha256:"))
    sites = bundle["sites"]
    if tuple(sorted(map(int, sites))) != LAYERS[:len(sites)] or not sites:
        raise ValueError("reference bundle must contain a contiguous certified prefix")
    for layer, entry in sites.items():
        pieces = ("k",) if layer == "7" else ("k", "q")
        if set(entry) != {"weight", "pieces", "ranks"} or tuple(entry["pieces"]) != pieces:
            raise ValueError("unsupported QSA owned projection slice")
        require_sha(entry["weight"])
        if set(entry["ranks"]) != {"0", "1"}:
            raise ValueError("reference bundle requires both TP2 ranks")
        for cells in entry["ranks"].values():
            if set(cells) != set(placement):
                raise ValueError("reference bundle requires both authenticated packed geometries")
            for packed, cell in cells.items():
                if (set(cell) != {"first_row", "rows", "reference"}
                        or cell["first_row"] != placement[packed]
                        or set(cell["rows"]) != {"input", "raw-q", "raw-k"}
                        or set(cell["reference"]) != set(pieces)):
                    raise ValueError("invalid QSA owned reference cell")
                for digest in (*cell["rows"].values(), *cell["reference"].values()):
                    require_sha(digest)
            left, right = (cells[packed] for packed in placement)
            if left["rows"]["input"] != right["rows"]["input"] or left["reference"] != right["reference"]:
                raise ValueError("independent reference differs on the declared matched operands")
    return bundle


def build_bundle(directory, image, layers):
    sites = {}
    for layer in layers:
        key = json.loads((directory / f"qsa-layer{layer}-owned-seal.json").read_text())
        query = None if layer == 7 else json.loads((directory / f"qsa-layer{layer}-query-seal.json").read_text())
        if any(s["layer"] != layer or s["span"] != SPAN for s in (key, query) if s is not None):
            raise ValueError("seal is assigned to the wrong layer or span")
        if query is not None and (query["weight"] != key["weight"] or query["ranks"].keys() != key["ranks"].keys()):
            raise ValueError("Q and K seals certify different descriptors")
        entry = sites[str(layer)] = dict(weight=key["weight"], pieces=["k"] if query is None else ["k", "q"], ranks={})
        for rank, cells in key["ranks"].items():
            rank_cells = entry["ranks"][rank] = {}
            if query is not None and query["ranks"][rank].keys() != cells.keys():
                raise ValueError("Q and K seals certify different geometries")
            for packed, k in cells.items():
                ref = {"k": k["focal_k_reference"]}
                if query is not None:
                    q = query["ranks"][rank][packed]
                    if q["first_row"] != k["first_row"] or q["rows"] != k["rows"]:
                        raise ValueError("Q and K seals certify different stock operands")
                    ref["q"] = q["focal_q_reference"]
                rank_cells[packed] = dict(first_row=k["first_row"], rows=k["rows"], reference=ref)
    return validate(dict(version=1, descriptor=FAMILY, image=image, sites=sites))


def load_bundle(path: Path, expected_digest):
    require_sha(expected_digest)
    with path.open("rb") as stream:
        raw = stream.read(128 * 1024 + 1)
    if len(raw) > 128 * 1024 or sha256(raw).hexdigest() != expected_digest:
        raise ValueError("QSA bundle exceeds its bound or fails authentication")
    return validate(json.loads(raw))


def resolve_owned_prefill(bundle, owner, requests, positions, query_starts, *, graph_mode, padded_rows):
    """Admit a named experiment from live scheduler metadata before projection.

    Unrelated requests retain stock behavior. A marked owner must run in an
    authenticated PIECEWISE geometry or the experiment fails explicitly.
    The bundle is loaded and authenticated once before runner use.
    """
    first = 10880
    if not isinstance(owner, str) or not owner:
        raise ValueError("QSA experiment requires an explicit owner")
    plan = {owner: (first, first + SPAN - 1)}
    owners = [slot for slot, request in enumerate(requests) if projection_owner(request, plan) == owner]
    if not owners:
        return None
    if len(owners) != 1:
        raise ValueError("QSA experiment owner must resolve to one live request")
    placement = PLACEMENT if bundle["version"] == 1 else PEER_GEOMETRY_PLACEMENT
    packed = len(positions)
    slot, = owners
    if (len(query_starts) <= slot + 1
            or not 0 <= query_starts[slot] <= query_starts[slot + 1] <= packed):
        raise ValueError("invalid QSA experiment owner slot")
    owner_positions = positions[query_starts[slot]:query_starts[slot + 1]]
    if not any(first <= position < first + SPAN for position in owner_positions):
        return None
    physical = placement.get(str(packed))
    if graph_mode != "PIECEWISE" or padded_rows != packed or physical is None:
        raise ValueError("QSA experiment does not support the live graph mode or geometry")
    resolved = sealed_prefill_bounds(requests, positions, query_starts, plan,
                                    first=first, span=SPAN, packed_sizes=(packed,))
    if resolved is None or resolved[1] != physical:
        raise ValueError("QSA experiment owner is outside its sealed physical placement")
    return slice(physical, physical + SPAN)


def admit_cell(bundle, layer, rank, packed, first, span, weight, rows):
    site = bundle["sites"].get(str(layer))
    cell = site and site["ranks"].get(str(rank), {}).get(str(packed))
    message = "live QSA descriptor, owner or stock operands do not match the reference bundle"
    if cell is None or span != SPAN or cell["first_row"] != first:
        raise ValueError(f"{message} (layer {layer}, rank {rank}: placement)")
    mismatches = [name for name in cell["rows"] if rows.get(name) != cell["rows"][name]]
    if rows.keys() != cell["rows"].keys():
        mismatches.append("operand fields")
    if site["weight"] != weight:
        mismatches.append("weight")
    if mismatches:
        fields = ", ".join(mismatches)
        raise ValueError(f"{message} (layer {layer}, rank {rank}: {fields})")
    return cell["reference"]
