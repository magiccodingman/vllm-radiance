"""Observe layer-five MoE only after the staged MLP output has been localized."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from stage_layer5_staged_candidate import copy_sealed_inputs, digest


MODEL = "126a52942f09a3407a4ba7099eb02b6c6eb2c045ba4a1549e871c63e1563b507"
BOUNDARY = "c595d1fe7860572e3f9cedda8d281223e016c914ffa9b1c8499ed1b950353697"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"ambiguous layer-five MoE trace anchor: {old!r}")
    return text.replace(old, new)


def stage(reference, target, *, layer=5):
    if layer not in (5, 6, 7, 8, 9, 10, 11, 12):
        raise ValueError("unsupported scoped MoE capture layer")
    site = "mlp" if layer == 5 else f"layer{layer}-mlp"
    if (target.parent != reference.parent or any(target.iterdir())
            or not target.name.startswith(f"ie026-a12-layer{layer}-moe-capture-")):
        raise ValueError("layer-five MoE capture needs fresh sibling scratch")
    if ((reference / "exit-status.txt").read_text().strip() != "0"
            or not (reference / "restored-stream.json").stat().st_size):
        raise ValueError("layer-five MLP serving candidate did not restore")
    report = json.loads((reference / "assessment.json").read_bytes())
    if (report["run"] != reference.name or report["mode"] != "candidate" or report["site"] != site
            or len(report["wires"]) != 6 or [row["rank"] for row in report["ranks"]] != [0, 1]
            or any(len(arm["receipts"]) != 6 for arm in report["ranks"])):
        raise ValueError("incomplete layer-five MLP candidate assessment")
    for rank in report["ranks"]:
        for wave in rank["receipts"][4:]:
            if wave["first_decoder_history_difference_vs_solo"] != f"{layer}:mlp-output":
                raise ValueError("matched-input layer-five MoE is not the first open boundary")
    inputs = copy_sealed_inputs(reference, target)
    sources = (
        ("hooks/model.py", MODEL,
         (("if self.layer_idx in (0, 1, 2, 3, 4):\n                mlp_out = self.mlp(",
           "if self.layer_idx in (0, 1, 2, 3, 4, 5):\n                mlp_out = self.mlp("),)),
        ("ie026_qwen4_prefill_boundary.py", BOUNDARY,
         (("_moe_history_count = dict.fromkeys((0, 1, 2, 3, 4), 0)",
           "_moe_history_count = dict.fromkeys((0, 1, 2, 3, 4, 5), 0)"),
          ("capture = layer in (0, 1, 3, 4) and", "capture = layer in (0, 1, 3, 4, 5) and"))),
    )
    if layer == 6:
        sources = (
            ("hooks/model.py", "e8d33122a9202f03071d2bab3bfa3bfb3b87d2886052d1d0c1a8094c9977133b",
             (("if self.layer_idx in (0, 1, 2, 3, 4, 5):\n                mlp_out = self.mlp(",
               "if self.layer_idx in (0, 1, 2, 3, 4, 5, 6):\n                mlp_out = self.mlp("),)),
            ("ie026_qwen4_prefill_boundary.py", "5cd98b59e8f9c1caa87f764be1abb136d322e38c3f0de8863fc9ebc9255e0050",
             (("_moe_history_count = dict.fromkeys((0, 1, 2, 3, 4, 5), 0)",
               "_moe_history_count = dict.fromkeys((0, 1, 2, 3, 4, 5, 6), 0)"),
              ("capture = layer in (0, 1, 3, 4, 5) and", "capture = layer in (0, 1, 3, 4, 5, 6) and"))),
        )
    if layer == 7:
        sources = (
            ("hooks/model.py", "0b1bfd654e448fe8b27e6995e3f8652c1475fb9fc7e2f9727663e5d60989abae",
             (("if self.layer_idx in (0, 1, 2, 3, 4, 5, 6):\n                mlp_out = self.mlp(",
               "if self.layer_idx in (0, 1, 2, 3, 4, 5, 6, 7):\n                mlp_out = self.mlp("),)),
            ("ie026_qwen4_prefill_boundary.py", "b9f6477066a2eb6985d1a0fd30b73cc0a0f28973558b360d93219f24914421f9",
             (("_moe_history_count = dict.fromkeys((0, 1, 2, 3, 4, 5, 6), 0)",
               "_moe_history_count = dict.fromkeys((0, 1, 2, 3, 4, 5, 6, 7), 0)"),
              ("capture = layer in (0, 1, 3, 4, 5, 6) and", "capture = layer in (0, 1, 3, 4, 5, 6, 7) and"))),
        )
    if layer == 8:
        sources = (
            ("hooks/model.py", "bd4f86ab3833b3fd98bc67c2f606ffb51352794610e3225ccef6f37cdccd3cd7",
             (("if self.layer_idx in (0, 1, 2, 3, 4, 5, 6, 7):\n                mlp_out = self.mlp(",
               "if self.layer_idx in (0, 1, 2, 3, 4, 5, 6, 7, 8):\n                mlp_out = self.mlp("),)),
            ("ie026_qwen4_prefill_boundary.py", "a7a8e12a17aada1fdcca96a22a381f73fe3692d99c0b2bbb3816d4fefec1d26b",
             (("_moe_history_count = dict.fromkeys((0, 1, 2, 3, 4, 5, 6, 7), 0)",
               "_moe_history_count = dict.fromkeys((0, 1, 2, 3, 4, 5, 6, 7, 8), 0)"),
              ("capture = layer in (0, 1, 3, 4, 5, 6, 7) and", "capture = layer in (0, 1, 3, 4, 5, 6, 7, 8) and"))),
        )
    if layer == 9:
        sources = (
            ("hooks/model.py", "ab0b15750b18dd902a48d7493fe08f51066fbf3eea11f594042a6cf9d5953e5f",
             (("if self.layer_idx in (0, 1, 2, 3, 4, 5, 6, 7, 8):\n                mlp_out = self.mlp(",
               "if self.layer_idx in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9):\n                mlp_out = self.mlp("),)),
            ("ie026_qwen4_prefill_boundary.py", "c8765d62e757925e02c405c6d2cad04c45c3c2858ce6a2f0b71ffb4846d2999f",
             (("_moe_history_count = dict.fromkeys((0, 1, 2, 3, 4, 5, 6, 7, 8), 0)",
               "_moe_history_count = dict.fromkeys((0, 1, 2, 3, 4, 5, 6, 7, 8, 9), 0)"),
              ("capture = layer in (0, 1, 3, 4, 5, 6, 7, 8) and", "capture = layer in (0, 1, 3, 4, 5, 6, 7, 8, 9) and"))),
        )
    if layer == 10:
        sources = (
            ("hooks/model.py", "effeb1f25638e2f1f311b9d8f49e641fce3f909d3a400947f79f079a4cec2350",
             (("if self.layer_idx in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9):\n                mlp_out = self.mlp(",
               "if self.layer_idx in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10):\n                mlp_out = self.mlp("),)),
            ("ie026_qwen4_prefill_boundary.py", "1576d6c57ed13050201779d8ef5379e43d6cc0b6cbd7f5c803d06b7b042d0aae",
             (("_moe_history_count = dict.fromkeys((0, 1, 2, 3, 4, 5, 6, 7, 8, 9), 0)",
               "_moe_history_count = dict.fromkeys((0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10), 0)"),
              ("capture = layer in (0, 1, 3, 4, 5, 6, 7, 8, 9) and", "capture = layer in (0, 1, 3, 4, 5, 6, 7, 8, 9, 10) and"))),
        )
    if layer == 11:
        sources = (
            ("hooks/model.py", "b72b63c4be85795eade8fcf582981136b96425b2c47fa7e65f6338015abcf829",
             (("if self.layer_idx in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10):\n                mlp_out = self.mlp(",
               "if self.layer_idx in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11):\n                mlp_out = self.mlp("),)),
            ("ie026_qwen4_prefill_boundary.py", "50f58326cde544af5b8f9b7d4d49fdbba9a3d21a2d095f5753c3c9fb8e0bd829",
             (("_moe_history_count = dict.fromkeys((0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10), 0)",
               "_moe_history_count = dict.fromkeys((0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), 0)"),
              ("capture = layer in (0, 1, 3, 4, 5, 6, 7, 8, 9, 10) and",
               "capture = layer in (0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11) and"))),
        )
    if layer == 12:
        sources = (
            ("hooks/model.py", "9aaa388133d4d2b704259b9267a105904b8e9e79d17b74938031a821b8411bc9",
             (("if self.layer_idx in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11):\n                mlp_out = self.mlp(",
               "if self.layer_idx in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12):\n                mlp_out = self.mlp("),)),
            ("ie026_qwen4_prefill_boundary.py", "75c248bf356ad59358fa6c014113232f33576e1d4b4141a865f04e8d539f504e",
             (("_moe_history_count = dict.fromkeys((0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), 0)",
               "_moe_history_count = dict.fromkeys((0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), 0)"),
              ("capture = layer in (0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11) and",
               "capture = layer in (0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12) and"))),
        )
    for relative, expected, anchors in sources:
        path = target / relative
        payload = path.read_bytes()
        if sha256(payload).hexdigest() != expected:
            raise ValueError(f"layer-five MoE capture requires pinned source: {relative}")
        code = payload.decode()
        for old, new in anchors:
            code = replace_once(code, old, new)
        compile(code, relative, "exec")
        path.write_text(code)
    for relative in ("target/compose.yml", "run.sh"):
        path = target / relative
        source = replace_once(path.read_text(), reference.name + "-target", target.name + "-target")
        source = source.replace(str(reference), str(target))
        if relative == "run.sh":
            marker = f'touch "$r/observations/qsa-layer{layer}-mlp-combine-replay-enabled"\n'
            source = replace_once(source, marker, marker +
                                  f'touch "$r/observations/qsa-layer{layer}-moe-history-enabled"\n'
                                  f'touch "$r/observations/qsa-layer{layer}-moe-operands-enabled"\n')
        path.write_text(source)
    (target / "target/inputs.sha256").write_text(
        "".join(f"{digest(target / path)}  {target / path}\n" for path in inputs)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--layer", type=int, choices=(5, 6, 7, 8, 9, 10, 11, 12), default=5)
    args = parser.parse_args()
    stage(args.reference.resolve(strict=True), args.target.resolve(strict=True), layer=args.layer)
