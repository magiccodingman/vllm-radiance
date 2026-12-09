"""Extract only the matching kernel descriptors from a packaged Tensile index."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import zlib

import msgpack

FIELDS = ("workGroup", "macroTile", "matrixInstruction", "depthU", "staggerU",
          "staggerUMapping", "staggerStrideShift", "globalSplitU", "LocalSplitU",
          "streamK", "DirectToVgprB", "workGroupMapping", "globalAccumulation")


def descriptor(path, symbol):
    data = path.read_bytes()
    library = msgpack.unpackb(zlib.decompress(data), strict_map_key=False)
    name = symbol.strip().removesuffix(".kd")
    hits = []
    for sol in library["solutions"]:
        if sol.get("kernelName") == name:
            hits.append({"index": sol["index"], **{key: sol["sizeMapping"][key] for key in FIELDS}})
    if not hits:
        raise ValueError("exact symbol absent from the packaged index")
    return {"kernel": name, "index_file": path.name, "index_sha256": sha256(data).hexdigest(),
            "solutions": hits}


if __name__ == "__main__":
    print(json.dumps(descriptor(Path(sys.argv[1]), Path(sys.argv[2]).read_text()), indent=2))
