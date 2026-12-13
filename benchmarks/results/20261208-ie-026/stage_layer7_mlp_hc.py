"""Capture the first layer-seven MLP HyperConnection difference after QSA parity."""

import argparse
import json
from pathlib import Path

from stage_layer5_staged_candidate import copy_sealed_inputs, digest
from stage_layer6_attention_hc import rewrite


def stage(source, target, *, layer=7):
    if (source.parent != target.parent or any(target.iterdir())
            or not target.name.startswith(f"ie026-a12-layer{layer}-mlp-hc-")):
        raise ValueError("MLP HC trace requires fresh sibling scratch")
    if (source / "exit-status.txt").read_text().strip() != "0" or not (
        source / "restored-stream.json"
    ).stat().st_size:
        raise ValueError("QKV candidate did not restore")
    proof = json.loads((source / "assessment.json").read_bytes())
    if layer in (8, 9, 10, 12):
        if ((proof["run"], proof["layer"], proof["mode"]) != (source.name, layer, "candidate")
                or len(proof["wires"]) != 6 or [rank["rank"] for rank in proof["ranks"]] != [0, 1]
                or any(len(rank["readbacks"]) != 5 or len(rank["downstream"]) != 6 or any(
                    wave[f"layer{layer}_decoder_blocks_vs_solo"]["attention-output"]
                    or not wave[f"layer{layer}_decoder_blocks_vs_solo"]["mlp-input"]
                    for wave in rank["downstream"][4:]
                ) for rank in proof["ranks"])):
            raise ValueError("MLP input is not the authenticated open boundary")
    elif (proof["run"] != source.name or not proof["held_out_wire_exact"]
            or set(proof["ranks"]) != {"0", "1"} or any(
                rank["readbacks"] != 5 or len(rank["primary_mixed"]) != 2 or any(
                    wave["qsa_changed_blocks"]["projection-output"]
                    or wave["first_later_sampled_boundary"] != {"layer": layer, "stage": "mlp-input"}
                    for wave in rank["primary_mixed"]
                ) for rank in proof["ranks"].values()
            )):
        raise ValueError("QSA-layer MLP input is not the authenticated open boundary")
    inputs = copy_sealed_inputs(source, target)
    model = Path("hooks/model.py")
    observer = Path("ie026_qwen4_prefill_boundary.py")
    if not {model, observer} <= set(inputs):
        raise ValueError("MLP HC observer sources are outside the sealed inputs")
    if layer == 12:
        rewrite(target / model, "c46d10f58e24efa8598fe9f850c966e41177f3498eaa4a0d91ecab279523364b", (
            ("mlp_history_positions=positions if self.layer_idx in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11) else None,",
             "mlp_history_positions=positions if self.layer_idx in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12) else None,"),
        ))
        rewrite(target / observer, "deb7358ed2ff393ddbc69f450d31c80a849f49eb4faefea3321095ceee3f6bd9", (
            ('(layer in (3, 4, 5, 6, 7, 8, 9, 10, 11) and site == "mlp")',
             '(layer in (3, 4, 5, 6, 7, 8, 9, 10, 11, 12) and site == "mlp")'),
        ))
    elif layer == 11:
        rewrite(target / model, "30f92acd9f6638ee668f3b847de1046b1447f8a4cd35b60186b9987c93088fd4", (
            ("mlp_history_positions=positions if self.layer_idx in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10) else None,",
             "mlp_history_positions=positions if self.layer_idx in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11) else None,"),
        ))
        rewrite(target / observer, "f0cf08c3b423a4d4ef1c7f8e69d93234f8d3c3647e5f773f25075ac636f85c57", (
            ('(layer in (3, 4, 5, 6, 7, 8, 9, 10) and site == "mlp")',
             '(layer in (3, 4, 5, 6, 7, 8, 9, 10, 11) and site == "mlp")'),
        ))
    elif layer == 10:
        rewrite(target / model, "c3dc4ad23aef51a21cbb4e2e948865fadab95d642f145d96d1d4ad224f29edd3", (
            ("mlp_history_positions=positions if self.layer_idx in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9) else None,",
             "mlp_history_positions=positions if self.layer_idx in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10) else None,"),
        ))
        rewrite(target / observer, "00cdd09e5827bc4cc12096b9bc87b6672f57446f06683de8f50522f30bf2b909", (
            ('(layer in (3, 4, 5, 6, 7, 8, 9) and site == "mlp")',
             '(layer in (3, 4, 5, 6, 7, 8, 9, 10) and site == "mlp")'),
        ))
    elif layer == 9:
        rewrite(target / model, "0440e0c1dee291f046816dbf04b38ab408335d7cc6dbf375fbc8efa0043c5219", (
            ("mlp_history_positions=positions if self.layer_idx in (0, 1, 2, 3, 4, 5, 6, 7, 8) else None,",
             "mlp_history_positions=positions if self.layer_idx in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9) else None,"),
        ))
        rewrite(target / observer, "69bc0db334b077a6f549740716ea621e1253f0e26f6f4ac96c16169d42e5dd57", (
            ('(layer in (3, 4, 5, 6, 7, 8) and site == "mlp")',
             '(layer in (3, 4, 5, 6, 7, 8, 9) and site == "mlp")'),
        ))
    elif layer == 8:
        rewrite(target / model, "4e3dbddc9bda88a6520462fab4f6908b5c614fc18d7bc45df941d37f91599d7b", (
            ("mlp_history_positions=positions if self.layer_idx in (0, 1, 2, 3, 4, 5, 6, 7) else None,",
             "mlp_history_positions=positions if self.layer_idx in (0, 1, 2, 3, 4, 5, 6, 7, 8) else None,"),
        ))
        rewrite(target / observer, "9bb77593665017315048d4b5f155c3614bf04cb699032b260b244eab82f91bd9", (
            ('(layer in (3, 4, 5, 6, 7) and site == "mlp")',
             '(layer in (3, 4, 5, 6, 7, 8) and site == "mlp")'),
        ))
    else:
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
            name = f"layer{layer}-boundary-history" if layer in (8, 9, 10, 12) else f"layer{layer}-packed-trial"
            marker = f'"$r/observations/qsa-{name}-enabled"'
            if code.count(marker) != 1:
                raise ValueError("unexpected MLP capture activation")
            line_end = code.index("\n", code.index(marker))
            extra = f'\ntouch "$r/observations/qsa-layer{layer}-mlp-combine-replay-enabled"'
            code = code[:line_end] + extra + code[line_end:]
        path.write_text(code)
    (target / "target/inputs.sha256").write_text(
        "".join(f"{digest(target / path)}  {target / path}\n" for path in inputs)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "target"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--layer", type=int, choices=(7, 8, 9, 10, 11, 12), default=7)
    args = parser.parse_args()
    stage(args.source.resolve(strict=True), args.target.resolve(strict=True), layer=args.layer)
