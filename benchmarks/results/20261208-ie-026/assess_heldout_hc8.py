"""Locate and independently assess the held-out block-8 MLP transition."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from assess_heldout_gdn8 import compare_projection, grade_candidate as grade_gdn
from assess_heldout_qsa7_candidate import assess as grade_qsa
from assess_successor_stock_holdout import read
from replay_qwen4_hc_projection import load_weight


def certify_corrected_dictionary_down(observer, model, plan=None, *, layer=8, position=49):
    """Authenticate the corrected dictionary placements and replay the packed projection."""
    import numpy as np

    from assess_grouped_hc_down_exact import partition_counts
    from assess_heldout_dictionary_ple_candidate import assessed_placements
    from assess_heldout_qsa7 import capture
    from qwen_r9700_lab.dense_bf16_certificate import certified_tiles
    from replay_qwen4_hc_projection import digest

    placements, sealed = assessed_placements(observer)
    if sealed is None:
        raise ValueError("sealed dictionary placements are required")
    weight, components = load_weight(model, layer=layer, branch="mlp")
    weight_digest = digest(weight)
    ranks = {}
    for rank in (0, 1):
        cases = []
        for layout in placements:
            identity, frame = capture(observer, rank, *layout, weight_digest,
                                      family=f"hc{layer}", kind="down")
            inputs = frame["input"].view(torch.uint16).numpy()
            stock = frame["stock"].view(torch.uint16).numpy()
            if not cases:
                solo_identity, solo_inputs, solo_stock = identity, inputs, stock
                tiles = list(certified_tiles(inputs, weight.view(torch.uint16).numpy()))
                exact = np.concatenate([words for _, words, _ in tiles])
                fallbacks = sum(count for _, _, count in tiles)
            if identity != solo_identity or not np.array_equal(inputs, solo_inputs):
                raise ValueError(f"Block {layer} replay left the identical-operand witness")
            differences = [
                partition_counts(stock[index:index + 1], solo_stock[index:index + 1])
                for index in range(4)
            ]
            if any(part["injection"] or part["padding"] for part in differences):
                raise ValueError(f"Block {layer} replay changed stock injection or padding")
            cases.append(dict(layout=layout, input_sha256=digest(frame["input"]),
                              stock_sha256=digest(frame["stock"]), vs_solo=differences,
                              vs_exact=[partition_counts(stock[i:i + 1], exact[i:i + 1])
                                        for i in range(4)]))
        if plan is not None:
            prefix = plan / f"block{layer}-hc-down-rank{rank}"
            if layer == 8:
                payload = exact
            else:
                selected = position - 46
                if {i for case in cases for i, counts in enumerate(case["vs_solo"])
                        if counts["low_rank"]} != {selected}:
                    raise ValueError("Packed projection difference left the certified focal position")
                payload = solo_stock.copy()
                payload[selected, :256] = exact[selected, :256]
            canonical = torch.from_numpy(payload).view(torch.bfloat16)
            manifest = dict(
                rank=rank, positions=[46, 47, 48, 49], weight_sha256=weight_digest,
                input_sha256=cases[0]["input_sha256"], canonical_sha256=digest(canonical),
                arms=[dict(slot=slot, rows=rows, stock_sha256=case["stock_sha256"])
                      for (_, slot, rows), case in zip(placements, cases, strict=True)],
            )
            with prefix.with_suffix(".manifest").open("x") as stream:
                json.dump(manifest, stream)
            with prefix.with_suffix(".raw").open("xb") as stream:
                stream.write(payload.astype("<u2", copy=False).tobytes())
        ranks[rank] = dict(cases=cases, rounding_fallbacks=fallbacks,
                           exact_sha256=digest(torch.from_numpy(exact).view(torch.bfloat16)))
    return dict(sealed_placements=sealed, checkpoint_components=components,
                weight_sha256=weight_digest, ranks=ranks)


def grade_corrected_dictionary_down(root, control):
    """Verify the canonical application and determine how far parity propagates."""
    from hashlib import sha256

    from assess_heldout_dictionary_gdn_candidate import fingerprint
    from assess_heldout_dictionary_ple_candidate import assessed_placements
    from assess_writer_gdn5_apply import grade

    report = grade(root, control, native_consumers=True, qsa7_writer=True, inherited_writers=True)
    observer = root / "panel-1/observer"
    frozen = control / "panel-1/observer"
    placements, sealed = assessed_placements(observer)
    prior, prior_sealed = assessed_placements(frozen)
    if sealed is None or prior_sealed is None:
        raise ValueError("Block 8 causal comparison requires sealed placements")
    solo_step, solo_slot, _ = placements[0]
    downstream = (
        "mlp_hc8.down_effective", "mlp_hc8.silu", "mlp_hc8.up",
        "layer8.mlp_input", "layer8.mlp_result",
        "layer9.input", "layer9.attention_input", "gdn9.qkvz_input", "gdn9.qkvz_raw",
        "gdn9.conv", "gdn9.recurrent", "gdn9.normalized", "gdn9.out_local", "gdn9.out_reduced",
        *(f"exit.{layer:02d}.block" for layer in range(8, 13)),
    )
    for rank, cases in report["ranks"].items():
        prefix = observer / f"block8-hc-down-rank{rank}"
        plan = read(prefix.with_suffix(".manifest"))
        payload = prefix.with_suffix(".raw").read_bytes()
        stride = 272 * 2
        if len(payload) != 4 * stride or sha256(payload).hexdigest() != plan["canonical_sha256"]:
            raise ValueError("Block 8 causal plan payload failed authentication")
        expected_rows = [sha256(payload[i:i + stride]).hexdigest() for i in range(0, len(payload), stride)]
        solo = {site: fingerprint(observer, rank, solo_step, solo_slot, site) for site in downstream}
        for (step, slot, rows), (old_step, old_slot, old_rows), case in zip(
                placements, prior, cases, strict=True):
            if (slot, rows) != (old_slot, old_rows):
                raise ValueError("Block 8 causal run changed placement")
            for site in ("mlp_hc8.norm", "mlp_hc8.down_packed", "gdn8.out_reduced"):
                if fingerprint(observer, rank, step, slot, site) != fingerprint(
                        frozen, rank, old_step, old_slot, site):
                    raise ValueError(f"Block 8 application changed frozen {site}")
            stock_hashes = {item["stock_sha256"] for item in plan["arms"]
                            if (item["slot"], item["rows"]) == (slot, rows)}
            stock_hash, = stock_hashes
            receipt = read(observer / f"dictionary-gdn8-hc-down-apply-rank-{rank}-step-{step:03}.json")
            if receipt != dict(rank=rank, step=step, slot=slot, rows=rows, peers_exact=True,
                               canonical_sha256=plan["canonical_sha256"], stock_sha256=stock_hash):
                raise ValueError("Block 8 application receipt failed authentication")
            if fingerprint(observer, rank, step, slot, "mlp_hc8.down_effective") != expected_rows:
                raise ValueError("Block 8 effective projection differs from the CPU reference")
            case["block8_canonical_frontier"] = {
                site: [46 + i for i, (a, b) in enumerate(zip(
                    hashes, fingerprint(observer, rank, step, slot, site), strict=True)) if a != b]
                for site, hashes in solo.items()
            }
    report["sealed_placements"] = sealed
    return report


def stage_receipts(observer, rank, step, slot):
    taps = {}
    for prefix in ("attn_hc8.", "mlp_hc8."):
        for path in observer.glob(f"heldout-{prefix}*-rank-{rank}-step-{step:03}.json"):
            item = read(path)
            if (item["rank"], item["step"], item["slot"], len(item["sha256"])) != (
                rank, step, slot, 4
            ) or not item["site"].startswith(prefix):
                raise ValueError("invalid block-8 HyperConnection boundary receipt")
            taps[item["site"]] = item["sha256"]
    if not {"mlp_hc8.residual_in", "mlp_hc8.block_in", "mlp_hc8.injection_in"} <= taps.keys():
        raise ValueError("missing block-8 MLP transition inputs")
    return taps


def assess(root, stock, prior, model):
    current, old = (grade_qsa(run, stock) for run in (root, prior))
    observer = root / "panel-1/observer"
    packed, _ = load_weight(model, layer=8, branch="mlp")
    index = read(model / "model.safetensors.index.json")["weight_map"]
    key = "model.language_model.layers.8.mlp_hyper_connection.input_mix_weight_up.weight"
    with safe_open(model / index[key], framework="pt", device="cpu") as shard:
        up = shard.get_tensor(key)
    if up.shape != (8192, 256) or up.dtype != torch.bfloat16:
        raise ValueError("unexpected block-8 HC-up checkpoint descriptor")
    ranks = {}
    for rank in (0, 1):
        if current["ranks"][rank]["comparisons"] != old["ranks"][rank]["comparisons"]:
            raise ValueError("HC taps changed the previous combined candidate behavior")
        layouts = [(item["step"], item["slot"], item["rows"]) for item in current["ranks"][rank]["receipts"]]
        solo = stage_receipts(observer, rank, *layouts[0][:2])
        differences = []
        for step, slot, rows in layouts[1:]:
            other = stage_receipts(observer, rank, step, slot)
            if solo.keys() != other.keys():
                raise ValueError("held-out HyperConnection site coverage differs")
            diffs = {site: [45 + i for i, (a, b) in enumerate(zip(values, other[site], strict=True)) if a != b]
                     for site, values in solo.items() if values != other[site]}
            differences.append(dict(step=step, slot=slot, rows=rows, different_sites=diffs))
        projections = {}
        if {"mlp_hc8.norm", "mlp_hc8.down_packed", "mlp_hc8.silu", "mlp_hc8.up"} <= solo.keys():
            projections = {kind: compare_projection(observer, rank, layouts, kind, weight, family="hc8")
                           for kind, weight in (("down", packed), ("up", up))}
        ranks[rank] = dict(observed_sites=sorted(solo), differences=differences, projections=projections)
    return dict(ranks=ranks, restored_stream=current["restored_stream"])


def grade_candidate(root, stock, prior, model):
    report = grade_gdn(root, stock, prior, model)
    baseline = grade_gdn(prior, stock, prior, model)
    observer = root / "panel-1/observer"
    old_observer = prior / "panel-1/observer"
    certificate = read(observer / "heldout-qsa7-reference.seal")["hc8"]
    for rank in (0, 1):
        current, old = (receipt["ranks"][rank] for receipt in (report, baseline))
        sites = stage_receipts(old_observer, rank, old["receipts"][0]["step"], 0)
        previous_solo = sites["mlp_hc8.down_packed"]
        old_by_layout = [(x["rows"], x["slot"]) for x in old["gdn8"]]
        if [(x["rows"], x["slot"]) for x in current["gdn8"]] != old_by_layout:
            raise ValueError("held-out HC8 candidate changed the placement census")
        current["hc8"] = []
        for new, control in zip(current["gdn8"], old["gdn8"], strict=True):
            step, slot, rows = (new[key] for key in ("step", "slot", "rows"))
            for kind in ("qkvz", "out"):
                for key in ("input_sha256", "output_sha256", "certified_words"):
                    if new["projections"][kind][key] != control["projections"][kind][key]:
                        raise ValueError(f"held-out HC8 candidate changed the GDN8 {kind} {key}")
            apply = read(observer / f"heldout-hc8-down-apply-rank-{rank}-step-{step:03}.json")
            expected = dict(rank=rank, step=step, slot=slot, rows=rows, position=45,
                            output_sha256=certificate[str(rank)]["exact"], all_other_words_exact=True)
            if any(apply[k] != v for k, v in expected.items()):
                raise ValueError("held-out HC8 correction did not retain the certified scope")
            taps = stage_receipts(observer, rank, step, slot)
            previous = stage_receipts(old_observer, rank, control["step"], slot)
            preserved = ("residual_in", "block_in", "injection_in", "norm", "down_packed", "injection_out")
            if any(taps[f"mlp_hc8.{key}"] != previous[f"mlp_hc8.{key}"] for key in preserved):
                raise ValueError("HC8 candidate changed a pre-projection or injection boundary")
            if taps["mlp_hc8.down_effective"] != previous_solo:
                raise ValueError("effective HC8 packed output differs from certified solo")
            current["hc8"].append(dict(apply, effective_packed_exact=True,
                                       injection_exact=True))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "stock", "prior", "model"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--candidate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    grade = grade_candidate if args.candidate else assess
    print(json.dumps(grade(args.root, args.stock, args.prior, args.model), indent=2))
