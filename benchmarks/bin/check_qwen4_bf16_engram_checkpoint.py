"""Verify packaged direct Engram reads against stock BF16 checkpoint bytes."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import random
import re
import struct

import numpy as np


SHARD_KEY = re.compile(
    r"model\.language_model\.layers\.1\.ple\.ple_embedding\."
    r"ngram_embedding\.shard_(\d+)\.weight"
)


def open_shard_file(path, stack):
    direct = os.open(path, os.O_RDONLY | os.O_DIRECT)
    stack.callback(os.close, direct)
    buffered = stack.enter_context(path.open("rb"))
    header_length, = struct.unpack("<Q", buffered.read(8))
    if not 2 <= header_length <= 32 * 1024**2:
        raise ValueError(f"Invalid safetensors header length in {path}")
    header = json.loads(buffered.read(header_length))
    return direct, buffered.fileno(), 8 + header_length, header


def checkpoint_requests(model, stack):
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    shards = {}
    for key, filename in index.items():
        if match := SHARD_KEY.fullmatch(key):
            shards[int(match[1])] = key, filename
    if set(shards) != set(range(128)):
        raise ValueError("Expected exactly the 128 split AMD Qwen4 Engram shards")
    files = {}
    samples = []
    for number, (key, filename) in sorted(shards.items()):
        if filename not in files:
            files[filename] = open_shard_file(model / filename, stack)
        direct, buffered, data_start, header = files[filename]
        tensor = header[key]
        if tensor["dtype"] != "BF16":
            raise ValueError(f"Expected BF16 for shard {number}")
        rows, width = tensor["shape"]
        row_bytes = width * 2
        start, end = tensor["data_offsets"]
        if rows < 3 or row_bytes != 256 or end - start != rows * row_bytes:
            raise ValueError(f"Unexpected BF16 shard geometry for shard {number}")
        for row in (0, rows // 2, rows - 1):
            offset = data_start + start + row * row_bytes
            value = os.pread(buffered, row_bytes, offset)
            if len(value) != row_bytes:
                raise ValueError(f"Truncated reference row: {number}:{row}")
            samples.append((direct, offset, value, number, row))
    random.Random(19641).shuffle(samples)
    # Exercise deduplication without assuming the caller requests sorted rows.
    return samples + samples[::5]


def verify(model, backend, threads, depth):
    from vllm import fs_io_C

    actual_backend = fs_io_C.read_spans_init(threads, depth, backend == "io_uring")
    if actual_backend != backend:
        raise RuntimeError(f"Reader selected {actual_backend}, expected {backend}")
    with ExitStack() as stack:
        samples = checkpoint_requests(model, stack)
        output = np.empty((len(samples), 256), dtype=np.uint8)
        fs_io_C.batch_read_spans(
            np.asarray([item[0] for item in samples], dtype=np.int64),
            np.asarray([item[1] for item in samples], dtype=np.int64),
            256, output,
        )
        for row, (_, _, reference, shard, local_row) in zip(output, samples, strict=True):
            if row.tobytes() != reference:
                raise ValueError(f"BF16 row mismatch in shard {shard}, row {local_row}")
    return {"backend": actual_backend, "shards": 128, "verified_rows": len(samples),
            "row_bytes": 256, "threads": threads, "queue_depth": depth}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--backend", required=True, choices=("pread", "io_uring"))
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--queue-depth", type=int, default=16)
    args = parser.parse_args()
    print(json.dumps(verify(args.model, args.backend, args.threads, args.queue_depth)))


if __name__ == "__main__":
    main()
