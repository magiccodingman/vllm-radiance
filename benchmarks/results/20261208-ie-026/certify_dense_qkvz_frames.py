"""Certify the dense 2164-row focal QKVZ projection for both loaded TP shards on CPU."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import time

import numpy as np

from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16
from qwen_r9700_lab.dense_bf16_certificate import certified_tiles
from replay_dense_qkvz_frames import frames
from stage_dense_qkvz_retention import WEIGHTS


def partition(reference, solo, mixed):
    solo_bad = solo != reference
    mixed_bad = mixed != reference
    split = solo != mixed
    tally = lambda mask: int(np.count_nonzero(mask))
    cells = dict(all_equal=tally(~solo_bad & ~mixed_bad),
                 stock_agree_both_wrong=tally(~split & solo_bad),
                 only_solo_wrong=tally(solo_bad & ~mixed_bad),
                 only_mixed_wrong=tally(~solo_bad & mixed_bad),
                 all_three_distinct=tally(split & solo_bad & mixed_bad))
    a, b, c = tally(solo_bad), tally(mixed_bad), tally(split)
    if (sum(cells.values()) != reference.size
            or a != cells["only_solo_wrong"] + cells["stock_agree_both_wrong"] + cells["all_three_distinct"]
            or b != cells["only_mixed_wrong"] + cells["stock_agree_both_wrong"] + cells["all_three_distinct"]
            or c != cells["only_solo_wrong"] + cells["only_mixed_wrong"] + cells["all_three_distinct"]):
        raise ValueError("numerical agreement partition does not reconcile")
    return dict(word_partition=cells, solo_word_differences=a, mixed_word_differences=b,
                stock_solo_mixed_word_differences=c)


def certify(root, count):
    if len(list(Path("/proc/self/task").iterdir())) != 1:
        raise ValueError("require single-thread runtime and BLAS")
    limit, _ = resource.getrlimit(resource.RLIMIT_AS)
    if not 0 < limit <= 1024**3:
        raise ValueError("require address-space limit <= 1 GiB")
    result = {}
    for rank, (w, cases) in frames(root).items():
        begin = time.monotonic()
        weights = np.memmap(w, dtype="<u2", mode="r", shape=(6144, 2048))
        lhs = np.memmap(cases[0][0], dtype="<u2", mode="r", shape=(2164, 2048))
        native = [np.memmap(cases[i][1], dtype="<u2", mode="r", shape=(cases[i][2], 6144))[-2164:]
                  for i in (0, 4)]
        result_words = np.empty((count, 6144), dtype="<u2")
        sampled = fallbacks = 0
        rng = np.random.default_rng(20261211 + rank)
        for col in range(0, 6144, 512):
            panel = weights[col:col+512]
            for offset, words, repaired in certified_tiles(lhs[:count], panel, tile_rows=32):
                n = len(words)
                result_words[offset:offset+n, col:col+512] = words
                fallbacks += repaired
                r, c = int(rng.integers(n)), int(rng.integers(512))
                if words[r,c] != exact_dot_bf16(lhs[offset+r].tolist(), panel[c].tolist()):
                    raise ValueError("integer sample differs")
                sampled += 1
        result[rank] = dict(rows=count, columns=6144, K=2048, weight_sha256=WEIGHTS[rank],
                            input_sha256=sha256(lhs).hexdigest(), words=count*6144,
                            dense_focal_sha256=sha256(result_words).hexdigest(),
                            integer_fallbacks=fallbacks, independent_samples=sampled,
                            **partition(result_words, native[0][:count], native[1][:count]),
                            elapsed_s=time.monotonic()-begin, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                            as_limit_bytes=limit, threads=len(list(Path("/proc/self/task").iterdir())))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--rows", choices=(32, 2164), type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(certify(args.capture, args.rows), indent=2))
