"""Compare authenticated substitute-off and sealed QSA runs at the held geometry."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from assess_cached_qsa_verifier import verifier_observations
from assess_qsa_coupled import first_changed_token
from assess_qsa_cutoff_key_only import rows
from assess_qsa_peer_geometry import assess
from qwen_r9700_lab.invariance_screen import assess_target_fidelity
from qwen_r9700_lab.qsa_reference_bundle import LAYERS


def verify_inputs(off, sealed):
    manifests = []
    for root in (off, sealed):
        target = root / "target"
        declared = {}
        for line in (target / "inputs.sha256").read_text().splitlines():
            digest, path = line.split(maxsplit=1)
            name = Path(path).relative_to(target)
            if name in declared or sha256((target / name).read_bytes()).hexdigest() != digest:
                raise ValueError("immutable lane manifest does not authenticate its input")
            declared[name] = digest
        if declared.pop(Path("launch.sh"), None) is None:
            raise ValueError("immutable lane manifest does not bind the launch script")
        manifests.append(declared)
    if not manifests[0] or manifests[0] != manifests[1]:
        raise ValueError("substitution control changed the lane inputs")
    for name in ("run_cache_native_window_matrix.py", "run_cached_qsa_natural.py",
                 "qsa_held_history.py", "run_short_forced_panel.py", "run_natural_panel.py",
                 "native.sha256"):
        if (off / name).read_bytes() != (sealed / name).read_bytes():
            raise ValueError(f"substitution control changed {name}")
    for script in ("target/launch.sh", "run.sh", "matrix.sh"):
        reference = (sealed / script).read_text().replace(sealed.name, off.name)
        if script == "target/launch.sh":
            flag = "RADIANCE_QSA_PIECEWISE_APPLY_KEY="
            if reference.count(flag + "1") != 1:
                raise ValueError("sealed lane lacks one explicit substitution toggle")
            reference = reference.replace(flag + "1", flag + "0")
        if (off / script).read_text() != reference:
            raise ValueError(f"substitution control changed {script}")


def compare(off, sealed):
    verify_inputs(off, sealed)
    for rank in range(2):
        name = f"captures/qsa-piecewise-owned-key-rank{rank}.jsonl"
        if (off / "target" / name).exists():
            raise ValueError("substitution-off lane applied an owned projector")
        events = rows(sealed, name)
        if sorted(event["layer"] for event in events) != sorted(LAYERS * 3):
            raise ValueError("sealed lane lacks a full owned projection chain")
    for a, b in zip(rows(off, "held-width3.json"), rows(sealed, "held-width3.json"), strict=True):
        for control, candidate in zip(a["outputs"], b["outputs"], strict=True):
            for field in ("case", "prompt_sha256", "cached"):
                if a["label"] != b["label"] or control[field] != candidate[field]:
                    raise ValueError("substitution control changed the requested work")
    stock_panel, sealed_panel = [assess(root, sealed) for root in (off, sealed)]
    stock_obs, stock_desc = verifier_observations(off, off, selector_required=False)
    sealed_obs, sealed_desc = verifier_observations(sealed, sealed, selector_required=False)
    if stock_desc != sealed_desc:
        raise ValueError("substitution toggle changed the verifier surface contract")
    cross_arm = {}
    for placement in stock_panel["owner_geometry_both_ranks"]:
        prefix = f"{placement}:timestamp:"
        stock = [row for row in stock_obs if row.case.startswith(prefix)]
        candidate = [row for row in sealed_obs if row.case.startswith(prefix)]
        required = [(row.case, row.surface) for row in stock]
        cross_arm[placement] = assess_target_fidelity(required, stock, candidate)
    return dict(
        stock=stock_panel, sealed=sealed_panel,
        first_changed_within_arm={key: first_changed_token(root) for key, root in
                                  (("stock", off), ("sealed", sealed))},
        cross_arm_focal_fidelity=cross_arm,
        image=(sealed / "target/image-id.txt").read_text().strip(),
        run_manifests={root.name: sha256((root / "target/inputs.sha256").read_bytes()).hexdigest()
                       for root in (off, sealed)},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("off", type=Path)
    parser.add_argument("sealed", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.off, args.sealed), indent=2))
