"""Build CPU arithmetic comparators from authenticated private serial operands."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from assess_qwen38_conv_arithmetic import arithmetic, digest
from assess_qwen38_packet_rollover import check
from replay_qwen38_recurrent import reference


def compare(capture, receipt):
    rows = json.loads(receipt.read_text())
    check([row["rank"] for row in rows] == [0, 1], "incorrect rank inventory")
    report = []
    for row in rows:
        rank = row["rank"]
        check((row["position"], row["layer"]) == (24, 40), "wrong serial reference")
        path = capture / f"layer40-serial-operands-rank{rank}.pt"
        meta = path.stat()
        check(0 < meta.st_size <= 2 * 1024**2 + 65536 and meta.st_mode & 0o077 == 0,
              "private capture is out of bounds")
        values = torch.load(path, map_location="cpu", weights_only=True)
        check({name: digest(value) for name, value in values.items()} == row["conv"] | row["rec"],
              "private operands differ from the signed capture")
        window = torch.cat((values["history"], values["current"][:, None]), dim=1)
        conv = arithmetic(window.double().numpy(), values["weight"].double().numpy(),
                          np.zeros(5120, dtype=np.float64))
        next_conv = digest(window[:, 1:])
        result = {}
        for name, packed in conv.items():
            entry = dict(values, packed=packed[None], a=values["a"][None],
                         b=values["b"][None], native_output=packed)
            recurrent = {}
            for rounded in (False, True):
                out, next_state = reference(entry, 24, 8, rounded_beta=rounded)
                recurrent["bf16_beta" if rounded else "wide_beta"] = {
                    "output": digest(out), "next_state": digest(next_state),
                }
            result[name] = {"convolution": digest(packed), "recurrence": recurrent}
        report.append({"rank": rank, "next_conv": next_conv, "models": result})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("receipt", type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
