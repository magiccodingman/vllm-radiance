"""Compare an authenticated live HC-up digest with independent dense CPU BF16 words."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import time

import numpy as np
from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16
from qwen_r9700_lab.dense_bf16_certificate import certified_tiles
from audit_hc_up_sparse_consensus import operand_weight
from hc_up_witness_words import LIVE_DIGEST, authenticated_words


SITE = "layer2-attention"
INPUT = "10f1f3c3c70c04d2d8faef77999957ca6f7a34a9041784a3bf7a22e4ad543ab1"
WEIGHT = "f9419af64b1cb8991a03274b71bdc34915bd73088a2cc4505243d70c6626cc10"


def certify(operand, model, plan_path, row_count):
    begin = time.monotonic()
    plan_bytes = plan_path.read_bytes()
    witnesses = authenticated_words(0, plan_bytes)
    plan = json.loads(plan_bytes)
    solo, = [a for a in plan["full_intervention_plan"] if a["rows"] == 2164]
    if (solo["input_sha256"], plan["weight_sha256"], solo["start"], solo["span"]) != (
            INPUT, WEIGHT, 0, 2164):
        raise ValueError("sealed rank-zero plan differs from the selected live witness")
    if operand.is_symlink() or operand.stat().st_mode & 0o077 or operand.stat().st_size != 2164 * 256 * 2:
        raise ValueError("unexpected private operand mode or size")
    data = operand.read_bytes()
    if sha256(data).hexdigest() != INPUT:
        raise ValueError("uncustodied operand")
    lhs = np.frombuffer(data, "<u2").reshape(2164, 256)
    key, weight = operand_weight(model, SITE, WEIGHT)
    digest = sha256()
    fallbacks = checks = historical_checks = 0
    rng = np.random.default_rng(20261211)
    for offset, output, integer_count in certified_tiles(lhs[:row_count], weight):
        fallbacks += integer_count
        digest.update(output.tobytes(order="C"))
        for _ in range(3):
            row = int(rng.integers(len(output)))
            col = int(rng.integers(weight.shape[0]))
            if int(output[row,col]) != exact_dot_bf16(lhs[offset+row].tolist(), weight[col].tolist()):
                raise ValueError("independent integer sample differed")
            checks += 1
        for witness in witnesses:
            row, col = witness["row"], witness["column"]
            if offset <= row < offset + len(output):
                if int(output[row-offset,col]) != witness["integer_dot_word"]:
                    raise ValueError("historical exact consensus witness differed")
                historical_checks += 1
    full = row_count == len(lhs)
    value = digest.hexdigest()
    return dict(site=SITE, rank=0, rows=row_count, columns=8192, reduction=256, tile_rows=16,
                checkpoint_key=key, input_sha256=INPUT, weight_sha256=WEIGHT,
                dense_output_sha256=value, words=row_count*8192, integer_fallbacks=fallbacks,
                interval_certified=row_count*8192-fallbacks, integer_samples=checks,
                historical_integer_samples=historical_checks, sample_rng="PCG64:20261211",
                candidate_sha256=LIVE_DIGEST, historical_sha256=solo["expected_gate_sha256"],
                agrees_with_candidate=(value == LIVE_DIGEST) if full else None,
                agrees_with_historical=(value == solo["expected_gate_sha256"]) if full else None,
                elapsed_s=time.monotonic()-begin, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                threads=len(list(Path("/proc/self/task").iterdir())),
                numpy=np.__version__, blas=np.__config__.CONFIG["Build Dependencies"]["blas"]["name"],
                address_space_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("operand", "model", "plan"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--rows", type=int, choices=(16, 2164), required=True)
    args = parser.parse_args()
    print(json.dumps(certify(args.operand, args.model, args.plan, args.rows), indent=2))
