"""Compare the bounded Qwen4 before/after prefix-page observations."""

import argparse
import json
from pathlib import Path
import re

from qwen_r9700_lab.state_producer_trace import compare_tensor_fingerprints

KINDS = {"convolution", "recurrent"}


def assess(root, *, layers):
    off, on = (json.loads((root / f"{mode}.json").read_text()) for mode in ("off", "on"))
    for field in ("prompt_sha256", "prompt_tokens", "wire_sha256", "cached_tokens", "comparisons"):
        if off[field] != on[field]:
            raise ValueError(f"Observer changed {field}")
    if on["prompt_tokens"] != 2177:
        raise ValueError("Unexpected probe prompt geometry")
    output = []
    for rank in (0, 1):
        records = {}
        for arm in ("stock", "cert"):
            for role, phase in (("primer", "after"), ("resume", "before")):
                row = json.loads((root / "pages" / f"{arm}-{role}-rank{rank}.json").read_text())
                req = "ie026-mhm-cert-1401" if (arm, role) == ("cert", "primer") else f"ie026-cache-{arm}-{role}"
                if (row["rank"] != rank or row["phase"] != phase or row["prefix_tokens"] != 2176
                        or not re.fullmatch(rf"cmpl-{req}-0(?:-[0-9a-f]{{8}})?", row["request"])):
                    raise ValueError("Unexpected cache page observation identity")
                indexed = {}
                for page in row["pages"]:
                    layer = re.search(r"\.layers\.(\d+)\.", page["layer"])
                    selector = "scheduled_mamba_checkpoint" if role == "primer" else "mamba_precopy_source"
                    if (layer is None or int(layer[1]) in indexed or page["selector"] != selector):
                        raise ValueError("Unexpected cache page selector or duplicate layer")
                    indexed[int(layer[1])] = page
                records[arm, role] = indexed
        if any(rows.keys() != layers for rows in records.values()):
            raise ValueError("Incomplete rank-local planned layer coverage")
        for layer in sorted(layers):
            observed = {}
            for arm in ("stock", "cert"):
                after = records[arm, "primer"][layer]
                before = records[arm, "resume"][layer]
                if any(after[key] != before[key] for key in ("group", "layer", "block")):
                    raise ValueError("Prefix observation moved to a different physical page")
                observed[arm] = dict(group=before["group"], layer=before["layer"], block=before["block"],
                                     tensors=before["tensors"], write_read=compare_tensor_fingerprints(
                                         after["tensors"], before["tensors"], required=KINDS))
            stock, cert = observed["stock"], observed["cert"]
            if (stock["group"], stock["layer"]) != (cert["group"], cert["layer"]):
                raise ValueError("Producer arms used different layer or cache group")
            output.append(dict(rank=rank, layer=layer, observations=observed,
                               producer_comparison=compare_tensor_fingerprints(
                                   stock["tensors"], cert["tensors"], required=KINDS)))
    return dict(run=root.name, observer_wire_exact=True, prompt_sha256=on["prompt_sha256"], ranks=output)


ATTENTION_STAGES = ("qkv-input", "qkv", "selection", "query", "projection-input", "projection-output")
ATTENTION_ROWS = {"0", "1", "107", "875", "1423", "2174", "2175", "2176"}


def assess_attention(root):
    result = []
    for rank in (0, 1):
        stages = {}
        for site in ATTENTION_STAGES:
            stock, cert = (
                json.loads((root / "pages" / f"attention-{arm}-{site}-rank{rank}.json").read_text())
                for arm in ("stock", "cert")
            )
            for row, request in ((stock, "ie026-cache-stock-primer"), (cert, "ie026-mhm-cert-1401")):
                if (row["rank"] != rank or row["site"] != site or row["rows"].keys() != ATTENTION_ROWS
                        or not re.fullmatch(rf"cmpl-{request}-0(?:-[0-9a-f]{{8}})?", row["request"])
                        or row["shape"][0] != 2177
                        or any(not re.fullmatch(r"[0-9a-f]{64}", value) for value in row["rows"].values())):
                    raise ValueError(f"Unexpected layer-3 {site} observation")
            if any(stock[key] != cert[key] for key in ("shape", "dtype")):
                raise ValueError(f"Layer-3 {site} descriptor changed")
            unequal = [int(position) for position, value in stock["rows"].items()
                       if value != cert["rows"][position]]
            stages[site] = dict(shape=stock["shape"], dtype=stock["dtype"],
                                unequal_positions=sorted(unequal), stock_sha256=stock["rows"],
                                certified_sha256=cert["rows"])
        result.append(dict(rank=rank, stages=stages))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--layers", type=int, nargs="+", default=[2, 4, 24, 38])
    parser.add_argument("--attention", action="store_true")
    args = parser.parse_args()
    report = assess(args.run, layers=set(args.layers))
    if args.attention:
        report["layer3_attention"] = assess_attention(args.run)
    print(json.dumps(report, indent=2))
