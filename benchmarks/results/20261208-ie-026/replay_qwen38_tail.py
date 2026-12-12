"""Compare compact one-row replay with every authenticated GDN tail layer."""

import argparse
import json
from pathlib import Path

import torch

from assess_qwen38_conv_arithmetic import digest
from assess_qwen38_packet_rollover import check, checksum
from qwen38_layer40_tail_observer import TAIL
from replay_qwen38_layer40_serial import replay_operands
from replay_qwen38_recurrent import reference, stats


def replay_tail(capture, receipt, rank):
    rows = [row for row in json.loads(receipt.read_bytes()) if row["rank"] == rank]
    check([row["layer"] for row in rows] == list(TAIL), "incomplete rank tail inventory")
    results = []
    for row in rows:
        layer = row["layer"]
        path = capture / f"tail24-layer{layer}-rank{rank}.pt"
        meta = path.stat()
        check(0 < meta.st_size <= 4 * 1024**2 + 65536 and meta.st_mode & 0o077 == 0,
              "tail capture is out of bounds")
        check(checksum(path) == row["sha256"], "tail capture file changed")
        values = torch.load(path, map_location="cpu", weights_only=True)
        check({key: digest(t) for key, t in values.items()} == row["values"],
              "tail operand fingerprints changed")
        stock, r4d, next_conv, out, state, repeats = replay_operands(values)
        packed = torch.cat([values[name].flatten() for name in ("q", "k", "v")])
        expected = {"output": digest(values["output"]), "next_state": digest(values["next_state"])}
        entry = dict(values, packed=r4d[None], a=values["a"][None], b=values["b"][None],
                     native_output=r4d)
        cpu_out, cpu_state = reference(entry, 24, 8, rounded_beta=False)
        results.append({
            "rank": rank, "layer": layer, "exact_repeats": len(repeats),
            "stock_convolution": digest(stock), "r4d_convolution": digest(r4d),
            "next_conv": digest(next_conv), "r4d_recurrence": repeats[0],
            "verifier_convolution_exact": digest(r4d) == digest(packed),
            "verifier_recurrence_exact": repeats[0] == expected,
            "wide_beta_output": stats(out[0], cpu_out),
            "wide_beta_next_state": stats(state, cpu_state),
        })
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("rank", type=int, choices=(0, 1))
    print(json.dumps(replay_tail(**vars(parser.parse_args())), indent=2))
