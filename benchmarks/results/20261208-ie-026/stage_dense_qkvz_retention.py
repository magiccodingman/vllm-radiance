"""Stage opt-in, six-wave full native GDN QKVZ output/weight retention."""
import argparse
import ast
from pathlib import Path

ROWS = (2164, 2164, 2164, 2168, 2292, 2292)
# Original inputs plus full outputs and one rank-local weight, on both ranks.
REQUIRED = 2 * (sum(ROWS) * (2048 + 6144) * 2 + 6144 * 2048 * 2)
RESERVE = 1024 ** 3
FLAG = "qsa-layer2-dense-qkvz-raw-enabled"
WEIGHTS = ("e0838b10900d048e3efd9f1e4ca4dc1297292ecc8b3076fc02115cfdf674792a",
           "727a079c0040fe13fab6f1ad6a453b2a1fcb8d32e1e84ebdaab7099d31e1e8f4")


def prepare(source):
    def once(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError("capture source anchor missing or ambiguous")
        source = source.replace(old, new)
    once('*, prefix="moe"):', '*, prefix="moe", max_bytes=10 * 1024**2):')
    once('value.numel() * 2 > 10 * 1024**2:', 'value.numel() * 2 > max_bytes:')
    counter = "_layer2_gdn_operand_case" if "_layer2_gdn_operand_case >= 6" in source else "_gdn_operand_cases[layer]"
    anchor = '        if stage == "input":\n            if ' + counter + ' >= 6'
    once(anchor, f'''        dense_capture = layer == 2 and (root / "{FLAG}").is_file()
        if dense_capture and stage in ("input", "qkvz"):
            import shutil
            wave = {counter} - int(stage == "qkvz")
            columns = 2048 if stage == "input" else 6144
            if (rank not in (0, 1) or wave not in range(6) or rows != {ROWS!r}[wave]
                    or start != rows - 2164 or tuple(value.shape) != (rows, columns)
                    or value.dtype != torch.bfloat16 or tuple(value.stride()) != (columns, 1)):
                raise ValueError("dense QKVZ input/output layout or wave mismatch")
            required = {REQUIRED} if wave == 0 and stage == "input" else value.numel() * 2
            if shutil.disk_usage(root).free < required + {RESERVE}:
                raise ValueError("dense QKVZ capture scratch reserve would be exhausted")
            report["native_stride"] = list(value.stride())
            if stage == "qkvz":
                report["operand"] = retain_packed_bf16(root, value, rank, wave, "qkvz",
                    prefix="layer2-gdn", max_bytes=2292 * 6144 * 2)
                report["focal_start"] = start
                if wave == 0:
                    if (weight is None or weight.dtype != torch.bfloat16
                            or tuple(weight.shape) != (6144, 2048) or tuple(weight.stride()) != (2048, 1)):
                        raise ValueError("dense QKVZ loaded weight layout mismatch")
                    retained = retain_packed_bf16(root, weight, rank, wave, "weight",
                        prefix="layer2-gdn", max_bytes=6144 * 2048 * 2)
                    if retained["sha256"] != {WEIGHTS!r}[rank]:
                        raise ValueError("dense QKVZ weight differs from authenticated TP shard")
                    report["loaded_weight"] = retained
''' + anchor)
    ast.parse(source)
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    staged = prepare(args.source.read_text())
    with args.destination.open("x") as destination:
        destination.write(staged)
