"""Replay authenticated layer-40 operands in compact native scratch slots."""

import argparse
import json
from pathlib import Path

import torch

from assess_qwen38_conv_arithmetic import digest
from assess_qwen38_packet_rollover import check
from replay_qwen38_conv_native import replay as replay_conv
from replay_qwen38_recurrent import reference, stats


def replay_operands(values):
    from radiance_gdn import recurrent_update

    entry = dict(values, bias=None, storage_shape=(2, 5120, 3),
                 storage_strides=(1048576, 1, 5120), mixed_strides=(5120, 1),
                 accepted=1, verifier_offset=0)
    parts = values["current"].split((1024, 1024, 3072))
    stock, stock_next = replay_conv(entry, parts, "control", capture_state=True)
    r4d, r4d_next = replay_conv(entry, parts, "control", single_row_r4d=True,
                                capture_state=True)
    logical_next = torch.cat((values["history"][:, 1:], values["current"][:, None]), dim=1)
    check(digest(stock_next) == digest(r4d_next) == digest(logical_next),
          "wrong compact convolution update")
    q, k, v = (part.cuda().reshape(1, -1, 128).contiguous()
               for part in r4d.split((1024, 1024, 3072)))
    a, b, A, dt = (values[key].cuda() for key in ("a", "b", "A_log", "dt_bias"))
    compact = torch.zeros((2, 24, 128, 128), dtype=torch.float32, device=q.device)
    compact[1].copy_(values["entry_state"])
    out = torch.empty_like(v)
    starts = torch.tensor([0, 1], dtype=torch.int32, device=q.device)
    slot = torch.ones((1, 1), dtype=torch.int32, device=q.device)
    accepted = torch.ones(1, dtype=torch.int32, device=q.device)
    repeats = []
    for _ in range(2):
        compact[1].copy_(values["entry_state"])
        recurrent_update(q, k, v, a[None], b[None], A, dt, compact, out,
                         starts, slot, accepted, 1, 24, 8, 128**-0.5)
        check(torch.count_nonzero(compact[0]).item() == 0, "native recurrence touched sentinel")
        repeats.append({"output": digest(out), "next_state": digest(compact[1])})
    check(repeats[0] == repeats[1], "native recurrence was not repeatable")
    return stock, r4d, r4d_next, out, compact[1], repeats


def replay(root, receipt, cpu, rank):
    row, analytical = (json.loads(path.read_text())[rank] for path in (receipt, cpu))
    check(row["rank"] == analytical["rank"] == rank and
          (row["position"], row["layer"]) == (24, 40), "incorrect replay witness")
    path = root / f"layer40-serial-operands-rank{rank}.pt"
    meta = path.stat()
    check(0 < meta.st_size <= 2 * 1024**2 + 65536 and meta.st_mode & 0o077 == 0,
          "private capture is out of bounds")
    values = torch.load(path, map_location="cpu", weights_only=True)
    check({name: digest(value) for name, value in values.items()} == row["conv"] | row["rec"],
          "wrong native replay operands")
    stock, r4d, r4d_next, out, r4d_state, repeats = replay_operands(values)
    check(digest(r4d_next) == analytical["next_conv"], "CPU next-convolution state drift")
    candidates = analytical["models"]
    recurrence = repeats[0]
    entry = dict(values, packed=r4d[None], a=values["a"][None],
                 b=values["b"][None], native_output=r4d)
    errors = {}
    for rounded in (False, True):
        cpu_out, cpu_state = reference(entry, 24, 8, rounded_beta=rounded)
        errors["bf16_beta" if rounded else "wide_beta"] = {
            "output": stats(out[0], cpu_out), "next_state": stats(r4d_state, cpu_state),
        }
    return {
        "rank": rank,
        "stock_convolution": digest(stock),
        "r4d_convolution": digest(r4d),
        "next_conv": digest(r4d_next),
        "r4d_recurrence": recurrence,
        "exact_repeats": len(repeats),
        "cpu_recurrence_errors": errors,
        "cpu_conv_matches": [name for name, case in candidates.items()
                             if case["convolution"] == digest(r4d)],
        "cpu_joint_matches": [[name, beta] for name, case in candidates.items()
                               if case["convolution"] == digest(r4d)
                               for beta, ref in case["recurrence"].items() if ref == recurrence],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "receipt", "cpu"):
        parser.add_argument(name, type=Path)
    parser.add_argument("rank", type=int, choices=(0, 1))
    print(json.dumps(replay(**vars(parser.parse_args())), indent=2))
