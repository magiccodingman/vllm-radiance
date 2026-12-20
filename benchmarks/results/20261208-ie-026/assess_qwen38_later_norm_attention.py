"""Grade the fixed-row normalization shadow and layer-seven causal replay."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import stat

import torch

from assess_qwen38_holdout_decoder import compare, require


def read(path):
    return json.loads(path.read_bytes())


def digest(tensor):
    return sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def words(left, right):
    return int((left.view(torch.int16) != right.view(torch.int16)).sum())


def grade_norm(root, frozen, rank):
    operands = []
    for mode, packet in (("control", [14]), ("mtp", [12, 13, 14, 15])):
        folder = root / "capture" / mode
        path = folder / f"later-layer5-norm-p14-rank{rank}.pt"
        info = path.lstat()
        require(stat.S_ISREG(info.st_mode) and info.st_mode & 0o077 == 0
                and 0 < info.st_size <= 1024**2, "invalid normalization snapshot")
        record = torch.load(path, map_location="cpu", weights_only=True)
        require((record["rank"], record["position"], record["packet"]) == (rank, 14, packet),
                "incorrect pre-forward normalization owner")
        name = f"later-layer5-p14-rank{rank}.json"
        require((folder / name).read_bytes() == (frozen / "capture" / mode / name).read_bytes(),
                "normalization shadow changed the stock MLP trace")
        lane = record["values"]
        evidence = read(folder / name)["stages"]["norm"]
        require(evidence["inputs"] == [[digest(lane[key])] for key in ("hidden", "residual")]
                and evidence["output"] == [[digest(lane[key])] for key in ("stock_hidden", "stock_residual")],
                "pre-forward operands or stock output do not match the retained wire")
        operands.append(record)
    a, b = [record["values"] for record in operands]
    eps = operands[0]["eps"]
    require(0 < eps < 1 and eps == operands[1]["eps"]
            and all(torch.equal(a[key], b[key]) for key in ("hidden", "residual", "weight")),
            "serial and grouped normalization operands differ")
    accumulated = a["hidden"].double() + a["residual"].double()
    scale = (accumulated.square().mean() + eps).rsqrt()
    expected = (accumulated * scale * (1 + a["weight"].double())).to(a["hidden"].dtype)
    expected_residual = accumulated.to(a["hidden"].dtype)
    fixed_errors = {}
    for mode, record in zip(("control", "mtp"), (a, b), strict=True):
        fixed_errors[mode] = {
            "fixed_vs_fp64_words": words(record["fixed_hidden"], expected),
            "single_vs_fp64_words": words(record["single_hidden"], expected),
            "fixed_vs_single_words": words(record["fixed_hidden"], record["single_hidden"]),
            "fixed_vs_serial_stock_words": words(record["fixed_hidden"], a["stock_hidden"]),
            "fixed_residual_exact": all(torch.equal(record[key], expected_residual)
                                        for key in ("fixed_residual", "single_residual", "stock_residual")),
            "stock_vs_fp64_words": words(record["stock_hidden"], expected),
        }
    return {"rank": rank, "position": 14, "pre_forward_operands_exact": True,
            "stock_hidden_difference_words": words(a["stock_hidden"], b["stock_hidden"]),
            "operand_sha256": {key: digest(a[key]) for key in ("hidden", "residual", "weight")},
            "canonical_hidden_sha256": digest(expected),
            "canonical_residual_sha256": digest(expected_residual),
            "stock_hidden_sha256": {"control": digest(a["stock_hidden"]),
                                    "mtp": digest(b["stock_hidden"])},
            "epsilon": eps, "fixed_row": fixed_errors}


def grade(root, frozen):
    require((root / "exit-status.txt").read_text().strip() == "0"
            and not (root / "watchdog-stop").exists(), "guarded replay failed")
    stream = read(root / "restored-stream.json")
    require(stream["done"] and stream["finish_events"] == 1 and stream["content_chunks"] > 0,
            "endpoint did not restore")
    require((root / "control.json").read_bytes() == (frozen / "control.json").read_bytes(),
            "passive serial wire changed")
    current, prior = [read(p / "mtp.json") for p in (root, frozen)]
    require(current.keys() == prior.keys()
            and all(current[k] == prior[k] for k in prior if k != "arms"),
            "verifier metadata changed")
    before, marked, after = current["arms"]
    require([before, after] == [prior["arms"][0], prior["arms"][2]] and marked["marked"]
            and marked["metrics"] == prior["arms"][1]["metrics"], "verifier controls changed")
    attention = []
    for rank in (0, 1):
        for name in (f"rank{rank}.jsonl", f"layers-rank{rank}.jsonl"):
            relative = Path("capture/control") / name
            require((root / relative).read_bytes() == (frozen / relative).read_bytes(),
                    "passive serial decoder traces changed")
        original = compare(frozen, 11, rank)["rows"]
        observed = compare(root, 11, rank)["rows"]
        require(observed[:2] == original[:2] and observed[2]["context_position"] == 13,
                "the original prefix or focal parity changed")
        name = f"later-layer7-p13-rank{rank}.json"
        candidate = read(root / "capture/mtp" / name)
        shadow = read(frozen / "capture/mtp" / name)
        serial = read(frozen / "capture/control" / name)
        require((candidate["rank"], candidate["position"], candidate["packet"])
                == (rank, 13, [12, 13, 14, 15]), "incorrect layer-seven packet owner")
        stages = candidate["stages"]
        before_core = {key: value for key, value in stages["core"].items() if key != "applied"}
        require(stages["qkv"] == shadow["stages"]["qkv"] and before_core == shadow["stages"]["core"]
                and stages["core"]["applied"] == {"output": serial["stages"]["core"]["output"],
                                                 "unowned_rows_exact": True},
                "layer-seven causal intervention missed the frozen oracle")
        attention.append({"rank": rank, "paged_output_exact": True, "unowned_rows_exact": True,
                          "projection_exact": stages["output"]["output"] == serial["stages"]["output"]["output"],
                          "decoder": observed[2:]})
    return {"run": root.name, "reference": frozen.name, "restored_stream": stream,
            "normalization_shadow": [grade_norm(root, frozen, rank) for rank in (0, 1)],
            "layer7_causal": attention}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("frozen", type=Path)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
