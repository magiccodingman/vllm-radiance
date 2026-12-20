"""Compare matched competitive QSA rows after a sealed K-only intervention."""
import argparse
import json
import math
from pathlib import Path


def rows(root, name):
    return [json.loads(line) for line in (root/"target"/name).read_text().splitlines()]


def assess(baseline, candidate, *, full_span=False, natural=False):
    fingerprint_fields = {"query", "key-bytes", "scores", "blocks", "selected"}
    labels = ("baseline", "swap", "later-peer")
    a, b = [rows(root,"held-width3.json") for root in (baseline,candidate)]
    if natural:
        from qwen_r9700_lab.natural_telemetry import exact_native_id

    outputs = {}
    owners = {}
    for label, left, right in zip(labels,a,b,strict=True):
        if left["label"] != label or right["label"] != label:
            raise ValueError("held replay arm order changed")
        cases = [output["case"] for output in left["outputs"]]
        if not cases or len(set(cases)) != len(cases):
            raise ValueError("held replay requires nonempty uniquely identified outputs")
        outputs[label] = {}
        if natural:
            if set(cases) != {"timestamp", "key"}:
                raise ValueError("natural replay lacks its prescribed request pair")
            owners[label] = tuple(next(x["owner"] for x in wave["outputs"]
                                       if x["case"] == "timestamp") for wave in (left, right))
        for x,y in zip(left["outputs"],right["outputs"],strict=True):
            match = ("case", "prompt_sha256", "cached") if natural else (
                "case", "history_sha256", "cached", "window_start")
            if any(x[k] != y[k] for k in match):
                raise ValueError("held replay changed request history or restore boundary")
            result = dict(committed_exact=x["committed"] == y["committed"], cached=y["cached"])
            if natural:
                if x.get("sampling") != y.get("sampling"):
                    raise ValueError("paired natural sampling configuration changed")
                if y["cached"] != 10880 or any(not 1 <= row["committed"] <= 8 for row in (x, y)):
                    raise ValueError("natural replay lacks required cached span or generation")
                result.update({field: x[key] == y[key] for field, key in (
                    ("token_exact", "token_sha256"), ("text_exact", "text_sha256"),
                    ("finish_exact", "finish"))})
            else:
                result["exact_flags_match"] = x["exact"] == y["exact"]
            outputs[label][x["case"]] = result
    report = {}
    for rank in (0,1):
        def observed(root, stem):
            return rows(root,f"captures/{stem}-rank{rank}.jsonl")

        left, right = [observed(root,"qsa-cutoff-margin") for root in (baseline,candidate)]
        stem = "qsa-selector-span-causal" if full_span else "qsa-selector-pair-causal"
        ops = observed(candidate,stem)
        selector_metadata = {}
        if natural:
            for root, margins in ((baseline, left), (candidate, right)):
                selectors = observed(root, "ie024-selector-prefill")
                for margin, selector in zip(margins, selectors, strict=True):
                    if any(selector[key] != margin[key]
                           for key in ("owner", "position", "visible", "fingerprints")):
                        raise ValueError("natural cutoff lacks matching selector geometry")
                selector_metadata[root] = selectors

        cells = {}
        for index, (label, original, altered, operation) in enumerate(
            zip(labels, left, right, ops, strict=True)
        ):
            if any(original[k]!=altered[k] for k in ("position","visible","budget","competitive")) or not altered["competitive"]:
                raise ValueError("competitive selection geometry changed")
            for observation in (original, altered):
                if set(observation["fingerprints"]) != fingerprint_fields:
                    raise ValueError("selector fingerprint panel is incomplete or unexpected")
                if not math.isfinite(observation["margin"]) or observation["margin"] < 0:
                    raise ValueError("competitive selector margin is invalid")
            if natural and any(not exact_native_id(row["owner"], owner)
                               for row, owner in zip((original, altered), owners[label], strict=True)):
                raise ValueError("selector observation does not belong to the natural focal request")
            if operation["owner"] != altered["owner"]:
                raise ValueError("selector intervention lacks logical owner custody")
            if full_span:
                if (operation["first"] != 10880 or operation["span"] != 1424
                        or operation.get("key_only") is not True or operation.get("query_preserved") is not True
                        or operation["key_sha256"] != operation["reference_key_sha256"]
                        or operation["implementation"] != "cpu_direct_round"):
                    raise ValueError("full-span K-only receipt changed the sealed arithmetic or Q")
                changed_keys = len(operation["changes"]["key"])
            else:
                if [x["target"] for x in operation["records"]] != ["query","key"]:
                    raise ValueError("K-only selector operation lacks shard custody")
                q,k = operation["records"]
                if (q["applied"] is not False or q["realized_sha256"]!=q["stock"]
                        or k["applied"] is not True or k["realized_sha256"]!=k["reference"]):
                    raise ValueError("query or key realized outside the sealed policy")
                changed_keys = int(k["changed"])
            same = {field: original["fingerprints"][field]==altered["fingerprints"][field]
                    for field in original["fingerprints"]}
            if not same["query"]:
                raise ValueError("normalized query changed during K-only intervention")
            cells[label] = dict(position=altered["position"],visible=altered["visible"],budget=altered["budget"],
                                stock_margin=original["margin"],canonical_k_margin=altered["margin"],
                                exact=same, raw_key_changed=bool(changed_keys), observed_cached=outputs[label])
            if natural:
                stock_shapes = selector_metadata[baseline][index]["shapes"]
                candidate_shapes = selector_metadata[candidate][index]["shapes"]
                if stock_shapes != candidate_shapes or stock_shapes["rows"] != (2846, 2846, 2853)[index]:
                    raise ValueError("natural replay selector batch geometry changed")
                cells[label]["selector_rows"] = stock_shapes["rows"]
            if full_span:
                cells[label]["changed_key_rows"] = changed_keys
        report[str(rank)] = cells
    return report


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("candidate",type=Path)
    parser.add_argument("--full-span", action="store_true")
    parser.add_argument("--natural", action="store_true")
    args=parser.parse_args()
    print(json.dumps(assess(args.baseline,args.candidate,full_span=args.full_span, natural=args.natural),indent=2))
