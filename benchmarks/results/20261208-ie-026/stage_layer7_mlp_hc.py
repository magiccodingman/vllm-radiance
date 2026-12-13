"""Capture the first layer-seven MLP HyperConnection difference after QSA parity."""

import argparse
import json
from pathlib import Path

from stage_layer5_staged_candidate import copy_sealed_inputs, digest
from stage_layer6_attention_hc import rewrite


def stage(source, target):
    if (source.parent != target.parent or any(target.iterdir())
            or not target.name.startswith("ie026-a12-layer7-mlp-hc-")):
        raise ValueError("MLP HC trace requires fresh sibling scratch")
    if (source / "exit-status.txt").read_text().strip() != "0" or not (
        source / "restored-stream.json"
    ).stat().st_size:
        raise ValueError("QKV candidate did not restore")
    proof = json.loads((source / "assessment.json").read_bytes())
    if (proof["run"] != source.name or not proof["held_out_wire_exact"]
            or set(proof["ranks"]) != {"0", "1"} or any(
                rank["readbacks"] != 5 or len(rank["primary_mixed"]) != 2 or any(
                    wave["qsa_changed_blocks"]["projection-output"]
                    or wave["first_later_sampled_boundary"] != {"layer": 7, "stage": "mlp-input"}
                    for wave in rank["primary_mixed"]
                ) for rank in proof["ranks"].values()
            )):
        raise ValueError("layer-seven MLP input is not the authenticated open boundary")
    inputs = copy_sealed_inputs(source, target)
    model = Path("hooks/model.py")
    observer = Path("ie026_qwen4_prefill_boundary.py")
    if not {model, observer} <= set(inputs):
        raise ValueError("MLP HC observer sources are outside the sealed inputs")
    rewrite(target / model, "433004d51e65bcb27a225a9ce17e2f719a5fc532eea826b8280b274c9462231d", (
        ("mlp_history_positions=positions if self.layer_idx in (0, 1, 2, 3, 4, 5, 6) else None,",
         "mlp_history_positions=positions if self.layer_idx in (0, 1, 2, 3, 4, 5, 6, 7) else None,"),
    ))
    rewrite(target / observer, "7aa4fe421bb08d06053b49a72dc20aa15f571cc48fd8eaafabaf8b838502ce69", (
        ('(layer in (3, 4, 5, 6) and site == "mlp")',
         '(layer in (3, 4, 5, 6, 7) and site == "mlp")'),
    ))
    for name in ("run.sh", "target/compose.yml"):
        path = target / name
        code = path.read_text()
        if code.count(source.name + "-target") != 1:
            raise ValueError("unexpected MLP HC runner identity")
        code = code.replace(source.name + "-target", target.name + "-target")
        if name.endswith(".yml"):
            if code.count(str(source) + "/observations:/radiance-observer") != 1:
                raise ValueError("unexpected MLP HC observation mount")
            code = code.replace(str(source) + "/", str(target) + "/")
        else:
            marker = 'touch "$r/observations/qsa-layer7-packed-trial-enabled"\n'
            if code.count(marker) != 1:
                raise ValueError("unexpected layer-seven QKV activation")
            code = code.replace(marker, marker + 'touch "$r/observations/qsa-layer7-mlp-combine-replay-enabled"\n')
        path.write_text(code)
    (target / "target/inputs.sha256").write_text(
        "".join(f"{digest(target / path)}  {target / path}\n" for path in inputs)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "target"):
        parser.add_argument(name, type=Path)
    stage(*(path.resolve(strict=True) for path in vars(parser.parse_args()).values()))
