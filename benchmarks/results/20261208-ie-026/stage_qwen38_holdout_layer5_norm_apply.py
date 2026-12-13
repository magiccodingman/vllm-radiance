"""Stage the canonical layer-five normalization only for the authenticated serial row."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from assess_qwen38_holdout_layer5 import digest, norm
from stage_qwen38_holdout_layer5_norm import HOOK, stage as capture_stage
from stage_qwen38_holdout_recurrent import replace


APPLY = '''
                    if role != "control":
                        raise ValueError("layer-five norm replacement requires the serial row")
                    from radiance_norm17_screen import fixed_row

                    rank = torch.distributed.get_rank()
                    ref = HOLDOUT_LAYER5_NORM[rank]
                    values = (*inputs, *result, weight)
                    focal = [digest(t[0]) for t in values[:4]] + [digest(weight)]
                    if focal != ref["serial"] or float(module.variance_epsilon) != ref["eps"]:
                        raise ValueError("layer-five serial norm operands or output changed")
                    normalized, added = fixed_row(*inputs, weight, module.variance_epsilon, True)
                    if digest(normalized[0]) != ref["normalized"] or digest(added[0]) != focal[3]:
                        raise ValueError("canonical norm missed its full-row output or residual oracle")
                    path = Path(f"/ie026-capture/norm12-l5-applied-rank{rank}.json")
                    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                    with os.fdopen(fd, "w") as stream:
                        json.dump(dict(rank=rank, position=12, layer=5, output=digest(normalized[0]),
                                       residual_exact=True), stream)
                    return normalized, result[1]
'''


def stage(source, capture, rounding):
    trace = json.loads((capture / "layer5-grade.json").read_text())
    native = json.loads((rounding / "native-replay.json").read_text())
    if (not trace["frozen_trace_exact"] or trace["layer"] != 5
            or (rounding / "exit-status.txt").read_text().strip() != "0"
            or [row["rank"] for row in native] != [0, 1]):
        raise ValueError("missing authenticated layer-five replay")
    refs = {}
    for row, evidence in zip(trace["ranks"], native, strict=True):
        rank = row["rank"]
        if (evidence["rank"] != rank or len(evidence["rounding"]) != 4
                or any(not cell["decisions"] or any(
                    check["nearer"] != "gpu" or check["gpu_word"] != check["stock_verifier_word"]
                    for check in cell["decisions"]
                ) for cell in evidence["rounding"])):
            raise ValueError("canonical midpoint decision did not reproduce")
        (a, ad), (b, bd) = [norm(capture, role, rank) for role in ("control", "mtp")]
        if row["normalization_capture"] != {"control": ad, "mtp": bd}:
            raise ValueError("captured normalization inputs changed")
        left, right = a["operands"], b["operands"]
        refs[rank] = dict(eps=a["eps"], normalized=digest(right["normalized"][0]),
                          serial=[digest(left[k][0]) for k in ("hidden", "residual", "normalized", "added")]
                          + [digest(left["weight"])])
    start = HOOK.index('                    names = ')
    end = HOOK.index('                stack.callback')
    text = replace(capture_stage(source, "control"), HOOK[start:end], APPLY + "\n")
    text += f"\nHOLDOUT_LAYER5_NORM = {refs!r}\n"
    compile(text, str(source), "exec")
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "capture", "rounding"):
        parser.add_argument(name, type=Path)
    print(stage(**vars(parser.parse_args())), end="")
