"""Certify a late QSA layer and compare the census after applying its references."""
import argparse
import json
from pathlib import Path

from assess_late_qsa_census import assess as census
from assess_qsa11_joint import waves_by_owner
from assess_qsa_coupled import by_wave
from assess_qsa_cutoff_key_only import rows
from assess_qsa_peer_placement import PLACEMENTS, assess as across_placement
from qwen_r9700_lab.diagnostic_contract import require_sha


def seal(run, prior, *, layer=19, require_frozen=True):
    current = census(run, prior, require_frozen=require_frozen)
    if require_frozen and current != census(prior, prior):
        raise ValueError("calibration perturbs the observed late census")
    weights, result = set(), {}
    for rank in (0, 1):
        cells = result[str(rank)] = {}
        for trace in by_wave(run, rank, "qsa-piecewise-key-reference", layer).values():
            packed = trace["packed"]
            if trace["first_row"] != {2846: 1422, 2853: 0}.get(packed):
                raise ValueError("layer-19 reference has wrong placement")
            weights.add(require_sha(trace["weight"]))
            for word in (*trace["rows"].values(), trace["focal_q_reference"], trace["focal_k_reference"]):
                require_sha(word)
            cell = {key: trace[key] for key in ("rows", "first_row", "focal_q_reference", "focal_k_reference")}
            if str(packed) in cells and cell != cells[str(packed)]:
                raise ValueError("identical geometry did not reproduce layer-19 calibration")
            cells[str(packed)] = cell
        if set(cells) != {"2846", "2853"}:
            raise ValueError("layer-19 calibration needs two matched geometries")
        a, b = (cells[k] for k in ("2846", "2853"))
        if (a["rows"]["input"] != b["rows"]["input"] or
                any(a[key] != b[key] for key in ("focal_q_reference", "focal_k_reference")) or
                any(a["rows"][key] == b["rows"][key] for key in ("raw-q", "raw-k"))):
            raise ValueError(f"layer {layer} stock contradiction or independent invariance did not reproduce")
    weight, = weights
    return dict(layer=layer, span=1424, weight=weight, ranks=result)


def write_runtime_seals(certificate, target):
    """Write the two runtime views of a verified late Q/K calibration."""
    outputs = {}
    layer = certificate["layer"]
    for filename, digest_field in (("query", "focal_q_reference"), ("owned", "focal_k_reference")):
        path = target / f"qsa-layer{layer}-{filename}-seal.json"
        if path.exists():
            raise FileExistsError(path)
        ranks = {
            rank: {shape: {key: cell[key] for key in ("first_row", "rows", digest_field)}
                   for shape, cell in cells.items()}
            for rank, cells in certificate["ranks"].items()
        }
        outputs[path] = json.dumps(dict(certificate, ranks=ranks), indent=2) + "\n"
    for path, content in outputs.items():
        with path.open("x") as stream:
            stream.write(content)


def compare(run, prior, *, layer=19):
    data = census(run, prior, require_frozen=False)
    key = json.loads((run / f"target/qsa-layer{layer}-owned-seal.json").read_text())
    query = json.loads((run / f"target/qsa-layer{layer}-query-seal.json").read_text())
    observations = {}
    for rank in (0, 1):
        for earlier in range(19, layer, 4):
            for stream in ("qsa-piecewise-owned-key", f"qsa{earlier}-query-applied"):
                observed, previous = (by_wave(arm, rank, stream, earlier) if stream == "qsa-piecewise-owned-key"
                                      else waves_by_owner(arm, rows(arm, f"captures/{stream}-rank{rank}.jsonl"))
                                      for arm in (run, prior))
                for wave in PLACEMENTS:
                    if {k:v for k,v in observed[wave].items() if k!="owner"} != {
                        k:v for k,v in previous[wave].items() if k!="owner"
                    }:
                        raise ValueError("late route changed an earlier sealed projection")
        observed_k = by_wave(run, rank, "qsa-piecewise-owned-key", layer)
        observed_q = waves_by_owner(run, rows(run, f"captures/qsa{layer}-query-applied-rank{rank}.jsonl"))
        observation = observations[str(rank)] = {}
        for wave in PLACEMENTS:
            k, q = observed_k[wave], observed_q[wave]
            packed = str(k["packed"])
            expected_k = key["ranks"][str(rank)][packed]
            expected_q = query["ranks"][str(rank)][packed]
            if (k["physical"] != expected_k["first_row"] or q["physical"] != expected_q["first_row"]
                    or k["reference_key_sha256"] != expected_k["focal_k_reference"]
                    or q["reference_sha256"] != expected_q["focal_q_reference"]
                    or not k["peer_key_stock"] or not q["peer_query_stock"]):
                raise ValueError("live projection does not realize both independent references")
            observation[wave] = dict(changed_key_rows=k["changed_key_rows"], changed_query_rows=q["changed_query_rows"])
    return dict(projection=observations, census=data, placement=across_placement(run, require_wire_exact=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=("seal", "compare"))
    p.add_argument("run", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("--layer", default=19, type=int, choices=(19, 23, 27, 31, 35, 39))
    p.add_argument("--after-intervention", action="store_true")
    p.add_argument("--write-runtime-seals", type=Path)
    args = p.parse_args()
    result = (seal(args.run, args.prior, layer=args.layer, require_frozen=not args.after_intervention)
              if args.arm == "seal" else compare(args.run, args.prior, layer=args.layer))
    if args.write_runtime_seals is not None:
        if args.arm != "seal":
            p.error("runtime seals require the seal action")
        write_runtime_seals(result, args.write_runtime_seals)
    print(json.dumps(result, indent=2))
