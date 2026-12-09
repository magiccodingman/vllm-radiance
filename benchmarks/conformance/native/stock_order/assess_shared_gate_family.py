"""Join real-rank shared gate/up qualification and the frozen checkpoint."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np

from assess_moe_boundary_probe import read
from assess_moe_site import checkpoint_tensor

KEY = re.compile(r"model\.language_model\.layers\.(\d+)\.mlp\.shared_expert\.gate_proj\.weight")
KERNEL = "wvSplitK_hf_sml_<__hip_bfloat16, 32, 2, 16, 8, 2, 1>"


def checkpoint_inventory(model):
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    inventory = {}
    for key in index:
        match = KEY.fullmatch(key)
        if not match:
            continue
        up_key = key.replace(".gate_proj.", ".up_proj.")
        gate, up = [checkpoint_tensor(model, index, name) for name in (key, up_key)]
        if gate.shape != (512, 2048) or gate.shape != up.shape:
            raise ValueError("unexpected checkpoint shared descriptor")
        inventory[match[1]] = [sha256(np.concatenate((gate[r*256:(r+1)*256],
                                                     up[r*256:(r+1)*256])).tobytes()).hexdigest()
                               for r in (0, 1)]
    return inventory


def qualified(arms, weight):
    solo, mixed = arms
    if any(a.get("excluded") for a in arms):
        return "unsupported descriptor"
    if solo["descriptor"] != mixed["descriptor"] or any(a["weight"] != weight for a in arms):
        return "checkpoint or layout drift"
    if not any(KERNEL in symbol for symbol in solo["symbols"]):
        return "missing or different M1 device dispatch"
    if not all(a["exact"] and a["permute"] and all(a["bounds"].values()) for a in arms):
        return "serial, peer, permutation or boundary mismatch"
    return None


def assess(run, prior, capture, model):
    new = run / "target"
    if read(new) != read(prior / "target"):
        raise ValueError("family observer changed frozen logit or peer digest")
    root = new / "captures"
    inventory = checkpoint_inventory(model)
    records, manifest = {}, {}
    for site, weights in inventory.items():
        ranks, passed, exclusions = {}, {}, {}
        for rank in (0, 1):
            paths = [root / f"ie022-screen-{site}-{arm}-family-trace-{rank}.json"
                     for arm in ("solo", "mixed")]
            if not all(path.exists() for path in paths):
                exclusions[rank] = "checkpoint site not observed in both live arms"
                continue
            arms = [json.loads(path.read_text()) for path in paths]
            ranks[rank] = arms
            if site == "7":
                for arm, row in zip(("solo", "mixed"), arms, strict=True):
                    previous = json.loads((capture / f"ie022-{arm}-family-trace-{rank}-shared.json").read_text())
                    if row["stock"] != previous["tensors"]["output"]["sha256"] and arm == "solo":
                        raise ValueError("layer 7 solo gate/up result drift")
                    if row["oracle"] != previous["tensors"]["oracle"]["sha256"]:
                        raise ValueError("layer 7 focal oracle drift")
                    if row["weight"] != previous["tensors"]["weight"]["sha256"]:
                        raise ValueError("layer 7 packed weight drift")
                    if arm == "solo" and not row["symbols"]:
                        if row["input"] != previous["tensors"]["input"]["sha256"]:
                            raise ValueError("layer 7 reused dispatch does not match activation")
                        row["symbols"] = previous["stock_kernels"]
                        row["dispatch_from_authenticated_initial_capture"] = True
            fail = qualified(arms, weights[rank])
            if fail:
                exclusions[rank] = fail
            else:
                passed[rank] = {k: arms[0][k] for k in ("descriptor", "weight")}
        records[site] = {"ranks": ranks, "exclusions": exclusions}
        if not exclusions and len(passed) == 2:
            manifest[site] = passed
    if "7" not in manifest:
        raise ValueError("observed first shared gate/up site did not qualify")
    return {"manifest": manifest, "records": records, "inventory": inventory, "observer_fidelity": True}


if __name__ == "__main__":
    print(json.dumps(assess(*map(Path, sys.argv[1:])), indent=2))
