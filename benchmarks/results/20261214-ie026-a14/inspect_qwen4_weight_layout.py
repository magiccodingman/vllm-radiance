"""Count checkpoint payloads from the local safetensors index and headers only."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path


HEADER_CAP = 8 * 1024**2


def inspect(root):
    raw_index = (root / "model.safetensors.index.json").read_bytes()
    index = json.loads(raw_index)["weight_map"]
    indexed = defaultdict(set)
    for name, shard in index.items():
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"invalid shard name {shard!r}")
        indexed[shard].add(name)

    sizes = Counter()
    kinds = Counter()
    header_identity = {}
    for shard, expected in sorted(indexed.items()):
        path = root / shard
        with path.open("rb") as stream:
            header_size = int.from_bytes(stream.read(8), "little")
            if not 0 < header_size <= HEADER_CAP:
                raise ValueError(f"unsupported header size in {shard}")
            raw_header = stream.read(header_size)
        header = json.loads(raw_header)
        header.pop("__metadata__", None)
        if header.keys() != expected:
            raise ValueError(f"header/index disagreement for {shard}")
        categories = set()
        limit = path.stat().st_size - 8 - header_size
        ranges = []
        for name, entry in header.items():
            begin, end = entry["data_offsets"]
            if not 0 <= begin <= end <= limit:
                raise ValueError(f"out-of-bounds tensor {name}")
            ranges.append((begin, end))
            category = "ngram_table" if ".ngram_embedding.shard_" in name else "other"
            categories.add(category)
            sizes[category] += end - begin
        end = 0
        for begin, next_end in sorted(ranges):
            if begin != end:
                raise ValueError(f"non-contiguous tensor payload in {shard}")
            end = next_end
        if end != limit:
            raise ValueError(f"header does not cover the shard payload in {shard}")
        kinds["+".join(sorted(categories))] += 1
        header_identity[shard] = sha256(raw_header).hexdigest()
    return {
        "index_sha256": sha256(raw_index).hexdigest(),
        "header_sha256": header_identity,
        "payload_bytes": dict(sizes),
        "shard_categories": dict(kinds),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    print(json.dumps(inspect(parser.parse_args().checkpoint), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
