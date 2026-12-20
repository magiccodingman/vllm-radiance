"""Trace layer-five MLP combine after the verified QKVZ serving candidate."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from stage_layer5_staged_candidate import copy_sealed_inputs, digest


MODEL = "a1e5e16fb986715c71ed8172f3105c7a1b7a977249af6edd73289ee5d093a015"
BOUNDARY = "19fefae8ff3673b476d082069ca3cd9e33c3b48df019d1724ecdf5af4c304b51"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"ambiguous layer-five MLP capture anchor: {old!r}")
    return text.replace(old, new)


def stage(reference, target):
    if (target.parent != reference.parent or any(target.iterdir())
            or not target.name.startswith("ie026-a12-layer5-mlp-capture-")):
        raise ValueError("layer-five MLP observer needs fresh sibling scratch")
    if ((reference / "exit-status.txt").read_text().strip() != "0"
            or not (reference / "restored-stream.json").stat().st_size):
        raise ValueError("layer-five QKVZ serving candidate did not restore")
    report = json.loads((reference / "assessment.json").read_bytes())
    if (report["run"] != reference.name or report["mode"] != "candidate"
            or len(report["wires"]) != 6 or [row["rank"] for row in report["ranks"]] != [0, 1]
            or any(len(row["readbacks"]) != 5 for row in report["ranks"])):
        raise ValueError("incomplete layer-five QKVZ candidate assessment")
    for rank in report["ranks"]:
        for wave in rank["downstream"][4:]:
            counts = wave["layer5_decoder_blocks_vs_solo"]
            if counts["attention-output"] or counts["mlp-hc-residual"] or counts["mlp-hc-injection"]:
                raise ValueError("layer-five MLP operands do not have a verified matched upstream path")
    inputs = copy_sealed_inputs(reference, target)
    for relative, expected, old, new in (
        ("hooks/model.py", MODEL,
         "mlp_history_positions=positions if self.layer_idx in (0, 1, 2, 3, 4) else None,",
         "mlp_history_positions=positions if self.layer_idx in (0, 1, 2, 3, 4, 5) else None,"),
        ("ie026_qwen4_prefill_boundary.py", BOUNDARY,
         '(layer in (3, 4) and site == "mlp")', '(layer in (3, 4, 5) and site == "mlp")'),
    ):
        path = target / relative
        payload = path.read_bytes()
        if sha256(payload).hexdigest() != expected:
            raise ValueError(f"layer-five MLP capture requires pinned source: {relative}")
        rendered = replace_once(payload.decode(), old, new)
        compile(rendered, relative, "exec")
        path.write_text(rendered)
    for relative in ("target/compose.yml", "run.sh"):
        path = target / relative
        source = replace_once(path.read_text(), reference.name + "-target", target.name + "-target")
        source = source.replace(str(reference), str(target))
        if relative == "run.sh":
            marker = 'touch "$r/observations/qsa-layer5-attention-combine-replay-enabled"\n'
            source = replace_once(source, marker, marker +
                                  'touch "$r/observations/qsa-layer5-mlp-combine-replay-enabled"\n')
        path.write_text(source)
    (target / "target/inputs.sha256").write_text(
        "".join(f"{digest(target / path)}  {target / path}\n" for path in inputs)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    stage(args.reference.resolve(strict=True), args.target.resolve(strict=True))
