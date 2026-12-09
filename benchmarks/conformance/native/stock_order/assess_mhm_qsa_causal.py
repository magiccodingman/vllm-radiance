"""Compare the sealed MHM QSA intervention with no-op and minimal-observer controls."""

import argparse
import json
from pathlib import Path

from assess_cache_native_window_matrix import assess
from assess_graph_layer_receipt import compare
from assess_graph_norm_dispatch import read_rows
from qwen_r9700_lab.natural_telemetry import exact_native_id


def owner_of(arm):
    focal, = (row for row in arm["outputs"] if row["case"] == "timestamp")
    return "ie004-" + focal["owner"]


def owned(rows, owner):
    row, = (row for row in rows if exact_native_id(row["owner"], owner))
    return row


def observer_policy(root, expected):
    for rank in (0, 1):
        for stem in ("qsa-projection-panel", "qsa-compressed-groups", "ie024-qsa-selected-prefill"):
            path = root / "captures" / f"{stem}-rank{rank}.jsonl"
            if (path.exists() and path.stat().st_size > 0) != expected:
                raise ValueError(f"unexpected observer state for {stem} on rank {rank}")


def assess_causal(stock, exact, noop, apply, minimal, *, verifier_position):
    variants = dict(stock=stock, exact=exact, noop=noop, apply=apply, minimal=minimal)
    reports = {key: assess(root, verifier_position, include_fingerprints=True)
               for key, root in variants.items()}
    if reports["noop"] != reports["stock"]:
        raise ValueError("MHM no-op did not reproduce the frozen stock verifier")
    if reports["minimal"] != reports["apply"]:
        raise ValueError("MHM apply did not reproduce with selected QSA observers disabled")
    for root, enabled in ((noop, True), (apply, True), (minimal, False)):
        observer_policy(root, enabled)
    captures = {}
    for key in ("noop", "apply", "minimal"):
        root = variants[key]
        manifest = json.loads((root / "qsa-selector-span-manifest.json").read_text())
        captures[key] = []
        for arm in read_rows(root / "held-width3.json"):
            owner = owner_of(arm)
            ranks = []
            for rank in (0, 1):
                raw = read_rows(root / "captures" / f"qsa-selector-span-causal-rank{rank}.jsonl")
                row = owned(raw, owner)
                expected = "noop" if key == "noop" else "apply"
                approved = {item["mhm_group2"] for item in manifest[str(rank)].values()}
                if (row["mhm_mode"] != expected or row["implementation"] != "mhm_group2"
                        or row["wrong_row_rejected"] is not True or row["first"] != 10880
                        or row["span"] != 1424 or row["output_digest"] not in approved):
                    raise ValueError("MHM causal receipt failed custody")
                record = {k: v for k, v in row.items() if k != "owner"}
                if key != "minimal":
                    selectors = read_rows(root / "captures" / f"ie024-selector-prefill-rank{rank}.jsonl")
                    record["selected_focal_sha256"] = owned(selectors, owner)["fingerprints"]["selected"]
                ranks.append(record)
            captures[key].append(dict(arm=arm["label"], ranks=ranks))
    for heavy, lean in zip(captures["apply"], captures["minimal"], strict=True):
        for a, b in zip(heavy["ranks"], lean["ranks"], strict=True):
            if {k: v for k, v in a.items() if k != "selected_focal_sha256"} != b:
                raise ValueError("MHM operand substitution changed with observers disabled")
    selector_effect = []
    state_effect = []
    for applied, direct in zip(read_rows(apply / "held-width3.json"),
                               read_rows(exact / "held-width3.json"), strict=True):
        if applied["label"] != direct["label"]:
            raise ValueError("MHM and direct control arm order differs")
        for rank in (0, 1):
            selectors = [
                owned(read_rows(root / "captures" / f"ie024-selector-prefill-rank{rank}.jsonl"),
                      owner_of(arm))
                for root, arm in ((apply, applied), (exact, direct))
            ]
            a, b = (item["fingerprints"] for item in selectors)
            if set(a) != set(b) or selectors[0]["position"] != selectors[1]["position"]:
                raise ValueError("MHM and direct selector stages or focal position differ")
            selector_effect.append(dict(arm=applied["label"], rank=rank,
                                        position=selectors[0]["position"],
                                        changed_stages=[key for key in a if a[key] != b[key]]))
            root_arms = ((apply, applied), (exact, direct))
            states = []
            for root, arm in root_arms:
                owner = owner_of(arm)
                entries = read_rows(root / "captures" / f"ie024-prefill-state-rank{rank}.jsonl")
                states.append({row["phase"]: (row["first"], row["last"], row["sha256"])
                               for row in entries if exact_native_id(row["owner"], owner)})
            state, direct_state = states
            if set(state) != {"read", "write"} or set(direct_state) != set(state):
                raise ValueError("MHM and direct prefill state phases differ")
            if any(state[key][:2] != direct_state[key][:2] for key in state):
                raise ValueError("MHM and direct prefill state spans differ")
            state_effect.append(dict(arm=applied["label"], rank=rank,
                                     changed_phases=[key for key in state if state[key] != direct_state[key]]))

    return dict(
        no_op_reproduces_frozen=True,
        selected_qsa_observers_off_exact=True,
        candidates=captures, selector_effect=selector_effect, state_effect=state_effect,
        verifier_effect=compare(apply, exact, verifier_position, require_gdn=True,
                                require_state=True, candidate=True),
        exact_reference_verifier_equal=reports["apply"] == reports["exact"],
        arms=[
            dict(label=a["label"],
                 exact_reference_fingerprints_changed=sum(
                     left != right for left, right in zip(
                         a["timestamp_fingerprints"], b["timestamp_fingerprints"], strict=True)))
            for a, b in zip(reports["apply"]["arms"], reports["exact"]["arms"], strict=True)
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stock", "exact", "noop", "apply", "minimal"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--verifier-position", type=int, required=True)
    print(json.dumps(assess_causal(**vars(parser.parse_args())), indent=2))
