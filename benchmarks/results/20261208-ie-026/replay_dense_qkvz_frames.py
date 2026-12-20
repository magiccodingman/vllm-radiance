"""Authenticate all six full native frames, then optionally replay the frozen GPU operator."""
import argparse
import hashlib
import json
from pathlib import Path

from assess_dense_qkvz_input import assess, read_lines
from stage_dense_qkvz_retention import ROWS, WEIGHTS


def raw_frame(root, receipt, name, rows, cols):
    path = root / name
    if (receipt["file"] != name or receipt["shape"] != [rows, cols] or path.is_symlink()
            or not path.is_file() or path.stat().st_size != rows * cols * 2 or path.stat().st_mode & 0o077):
        raise ValueError("raw retention descriptor or mode differs")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != receipt["sha256"]:
            raise ValueError("raw full matrix differs from receipt")
    return path


# Immutable peer prefixes from both PCliiaCA TP ranks. The dense intervention
# changes focal rows only. M2168 bypass and both 128-peer waves retain these bytes.
PEER_PREFIX = {2168: "dd3cb20f94028cd2d0105b02c1341d6cfd7038bb9fab150122abc8e5d61c61d2",
               2292: "37ec214302239e8db2932aed11c92dbff42d0d068558c8b7886df3b979c68b5c"}


def verify_peer_prefix(path, rows):
    if rows == 2164:
        return
    with path.open("rb") as stream:
        observed = hashlib.sha256(stream.read((rows - 2164) * 2048 * 2)).hexdigest()
    if observed != PEER_PREFIX[rows]:
        raise ValueError(f"peer prefix differs from frozen native input at M{rows}")


def verify_weight_descriptor(root, rank):
    expected = dict(rank=rank, layer=2, stage="qkvz", shape=[6144,2048], stride=[2048,1],
                    dtype="torch.bfloat16", sha256=WEIGHTS[rank])
    path = root / f"layer2-gdn-weight-qkvz-rank-{rank}.json"
    if path.is_symlink() or path.stat().st_size > 4096:
        raise ValueError("invalid native weight descriptor")
    if json.dumps(json.loads(path.read_bytes()),sort_keys=True) != json.dumps(expected,sort_keys=True):
        raise ValueError("independent native weight descriptor differs from loaded rank shard")


def frames(root):
    assess(root)
    obs = root / "observations"
    authenticated = {}
    for rank in (0, 1):
        events = read_lines(root, f"layer2-mixed-gdn-rank-{rank}.jsonl")
        projections = [x for x in events if x["stage"] == "qkvz"]
        inputs = [x for x in events if x["stage"] == "input"]
        if len(projections) != 6:
            raise ValueError("missing or duplicate QKVZ wave")
        verify_weight_descriptor(obs, rank)
        weight = projections[0]["loaded_weight"]
        if weight["sha256"] != WEIGHTS[rank]:
            raise ValueError("loaded weight is not the checkpoint-derived rank shard")
        w = raw_frame(obs, weight, f"layer2-gdn-rank{rank}-case0-weight.raw", 6144, 2048)
        cases = []
        for wave, (x, y, rows) in enumerate(zip(inputs, projections, ROWS, strict=True)):
            if (y["rank"], y["rows"], y["focal_start"], y["row_shape"], y["dtype"],
                x["native_stride"], y["native_stride"]) != (
                    rank, rows, rows-2164, [6144], "torch.bfloat16", [2048, 1], [6144, 1]):
                raise ValueError("native descriptor differs")
            a = raw_frame(obs, x["operand"], f"layer2-gdn-rank{rank}-case{wave}-input.raw", rows, 2048)
            verify_peer_prefix(a, rows)
            b = raw_frame(obs, y["operand"], f"layer2-gdn-rank{rank}-case{wave}-qkvz.raw", rows, 6144)
            with b.open("rb") as stream:
                stream.seek((rows-2164)*6144*2)
                expected = []
                for start in range(0, 2164, 64):
                    stop = min(2164, start+64)
                    data = stream.read((stop-start)*6144*2)
                    expected.append(dict(start=start, stop=stop, sha256=hashlib.sha256(data).hexdigest()))
                if y["history"] != expected:
                    raise ValueError("raw QKVZ output disagrees with native history")
            cases.append((a, b, rows, y["operand"]["sha256"]))
        authenticated[rank] = w, cases
    return authenticated


def replay(root):
    import torch
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
    results = {}
    for rank, (weight_path, cases) in frames(root).items():
        torch.cuda.set_device(rank)
        def load(path, rows, cols):
            return torch.from_file(str(path), size=rows*cols, dtype=torch.bfloat16).reshape(rows, cols).cuda()
        weight = load(weight_path, 6144, 2048)
        results[rank] = []
        for a, _, rows, expected in cases:
            z = rocm_unquantized_gemm_impl(load(a, rows, 2048), weight, None)
            if tuple(z.shape) != (rows,6144) or z.dtype != torch.bfloat16:
                raise ValueError("replay returned wrong native descriptor")
            actual = hashlib.sha256(z.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()
            if actual != expected:
                raise ValueError(f"native packed QKVZ replay mismatch rank={rank} rows={rows}")
            results[rank].append(actual)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    if args.native:
        print(json.dumps(replay(args.root)))
    else:
        print(json.dumps({r:[f[3] for f in cases] for r, (_,cases) in frames(args.root).items()}))
