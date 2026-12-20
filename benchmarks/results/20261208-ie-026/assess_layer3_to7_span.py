"""Locate the first unequal full focal producer after the validated causal chain."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from assess import wire
from assess_qsa3_causal import capture


ORDER = tuple(f"{layer}:{site}" for layer in range(3, 7)
              for site in ("attention-input","attention-output","mlp-input","mlp-output")) + (
    "7:attention-input",
)


def compare_spans(left, right):
    if set(left) != set(ORDER) or set(right) != set(ORDER):
        raise ValueError("did not observe the complete full-span producer chain")
    result = {}
    for name in ORDER:
        a, b = left[name], right[name]
        if len(a) != 1424 or len(b) != 1424:
            raise ValueError(f"incomplete request span at {name}")
        result[name] = [i for i,(x,y) in enumerate(zip(a,b,strict=True)) if x!=y]
    return result


def main():
    root=Path(sys.argv[1])
    address=Path("/nvme/lexar-1/workspace/scratch/qwen4-qualification/ie026-layer3-qsa-causal-retry-staged.txt")
    archived=Path(address.read_text().strip())/"receipts/canonical"
    live=root/"target"
    if wire(live) != wire(archived):
        raise ValueError("full span observer changed the causal wire")
    results = {}
    for rank in (0,1):
        for key in ("early-producers", "layer3-operands", "layer7-operands", "qsa3-causal", "qkvz-causal", "ple-causal"):
            a,b=(capture(directory,key,rank) for directory in (archived,live))
            if key == "early-producers":
                for row in a+b:
                    row["stages"].pop("1:gdn-full-input",None)
                    row["stages"].pop("2:gdn-full-input",None)
            if a != b:
                raise ValueError(f"full span observer changed archived {key} rank {rank}")
        a,b=(x["spans"] for x in capture(live,"producer-spans",rank))
        differences=compare_spans(a,b)
        # Confirm that the final layer-7 recorded activation is the actual
        # input to the QSA producer, rather than a nearby positional peer.
        for span,row in zip((a,b),capture(live,"layer7-operands",rank),strict=True):
            digest=sha256("".join(span["7:attention-input"]).encode("ascii")).hexdigest()
            if digest != row["rows"]["input"]:
                raise ValueError("layer-7 attention input is not the QSA owner input")
        first = next((name for name in ORDER if differences[name]), None)
        results[rank] = dict(first=first, counts={name:len(rows) for name,rows in differences.items()},
                             first_offsets=differences[first] if first else [])
    print(json.dumps(dict(fidelity=True,ranks=results),indent=2))


if __name__ == "__main__":
    main()
