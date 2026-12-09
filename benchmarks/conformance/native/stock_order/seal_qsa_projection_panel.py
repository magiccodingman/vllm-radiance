"""Seal a private QSA projection panel against its frozen verifier and checkpoint."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
from struct import unpack

from assess_cache_native_window_matrix import assess
from assess_graph_norm_dispatch import read_rows
from qwen_r9700_lab.diagnostic_contract import require_sha
from qwen_r9700_lab.natural_telemetry import exact_native_id


def checkpoint_weight(model, layer):
    key = f"model.language_model.layers.{layer}.self_attn.indexer.index_qk_proj.weight"
    mapping = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    with (model / mapping[key]).open("rb") as stream:
        header_size, = unpack("<Q", stream.read(8))
        if header_size > 16 * 1024**2:
            raise ValueError("checkpoint tensor metadata exceeds the parser bound")
        entry = json.loads(stream.read(header_size))[key]
        start, end = entry["data_offsets"]
        if (entry["dtype"], entry["shape"], end - start) != ("BF16", [640, 2048], 640 * 2048 * 2):
            raise ValueError("checkpoint QSA weight does not match the BF16 descriptor")
        stream.seek(8 + header_size + start)
        value = stream.read(end - start)
    if len(value) != end - start:
        raise ValueError("truncated checkpoint weight")
    return sha256(value).hexdigest()


def seal(run, control, *, layer, verifier_position, selector_position):
    frozen = assess(control, verifier_position, include_fingerprints=True)
    if assess(run, verifier_position, include_fingerprints=True) != frozen:
        raise ValueError("held-out capture changed frozen verifier fingerprints")
    captures = run / "captures"
    arms = read_rows(run / "held-width3.json")
    first, span = 10880, 1424
    ranks, fixtures = {}, []
    for rank in (0, 1):
        ranks[rank] = geometries = {}
        panels = read_rows(captures / f"qsa-projection-panel-rank{rank}.jsonl")
        selectors = read_rows(captures / f"ie024-selector-prefill-rank{rank}.jsonl")
        for arm in arms:
            timestamp, = [value for value in arm["outputs"] if value["case"] == "timestamp"]
            owner = "ie004-" + timestamp["owner"]
            panel, = [value for value in panels if exact_native_id(value["owner"], owner)]
            selector, = [value for value in selectors if exact_native_id(value["owner"], owner)]
            (packed, physical) = selector["shapes"]["rows"], selector["physical_row"]
            if ((panel["rank"], panel["layer"], panel["first"], panel["last"]) != (rank, layer, first, first + span - 1)
                    or selector["position"] != selector_position
                    or panel["first_row"] != physical - (selector_position - first)
                    or packed not in (2846, 2853) or not 0 <= panel["first_row"] <= packed - span):
                raise ValueError("projection panel failed rank, geometry or logical custody")
            fingerprints = panel["fingerprints"]
            if set(fingerprints) != {"input", "raw-q", "raw-k"} or any(len(rows) != span for rows in fingerprints.values()):
                raise ValueError("incomplete held-out projection fingerprints")
            rows = {name: sha256("".join(map(require_sha, values)).encode("ascii")).hexdigest()
                    for name, values in fingerprints.items()}
            record = dict(first_row=panel["first_row"], rows=rows)
            if geometries.setdefault(packed, record) != record:
                raise ValueError("frozen fixtures for a packed geometry differ across arms")

        if set(geometries) != {2846, 2853}:
            raise ValueError("missing held-out packed geometry")
        for packed in geometries:
            path = captures / f"qsa-private-panel-rank{rank}-m{packed}.pt"
            stat = path.stat()
            if stat.st_mode & 0o077 or not 0 < stat.st_size <= 16 * 1024**2:
                raise ValueError("private projection file exceeds its bounds")
            with path.open("rb") as stream:
                digest = file_digest(stream, "sha256").hexdigest()
            fixtures.append(dict(rank=rank, packed=packed, size=stat.st_size, file_sha256=digest))
    weight = checkpoint_weight(Path((run / "model-path.txt").read_text().strip()), layer)
    return dict(layer=layer, first=first, span=span, weight=weight, ranks=ranks,
                observer_exact=True, private_fixtures=fixtures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--verifier-position", type=int, required=True)
    parser.add_argument("--selector-position", type=int, required=True)
    print(json.dumps(seal(**vars(parser.parse_args())), indent=2))
