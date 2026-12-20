"""Authenticate the operands that fail the guarded serial layer at position 24."""

import argparse
import ast
import json
from pathlib import Path

from assess_qwen38_packet_rollover import check, checksum

EXPECTED = {"current", "a", "b"}


def grade(root, frozen, *, check_tensors=False):
    for line in (root / "target/inputs.sha256").read_text().splitlines():
        digest, filename = line.split("  ", 1)
        check(checksum(Path(filename)) == digest, "serial diagnostic input changed")
    stream = json.loads((root / "restored-stream.json").read_bytes())
    check((root / "exit-status.txt").read_text().strip() == "1"
          and not (root / "watchdog-stop").exists()
          and stream["done"] and stream["finish_events"] == 1
          and stream["content_chunks"] > 0, "missing expected rejection or restoration")
    refs = (root / "target/ie026_gdn_boundary.py").read_text().splitlines()
    (assignment,) = (line for line in refs if line.startswith("BAND_REFS="))
    references = ast.literal_eval(assignment.split("=", 1)[1])[24]["40"]
    results = []
    for rank in (0, 1):
        for name in ("control.json", f"capture/control/rank{rank}.jsonl",
                     f"capture/control/rollover-rank{rank}.jsonl",
                     f"capture/control/gdn-seam-24-layer38-rank{rank}.json"):
            check(checksum(root / name) == checksum(frozen / name), "frozen serial output changed")
        name = f"capture/control/rejected-band-rank{rank}.json"
        current, prior = (json.loads((d / name).read_bytes()) for d in (root, frozen))
        check({k: v for k, v in current.items() if k != "request"}
              == {k: v for k, v in prior.items() if k != "request"}, "serial rejection changed")
        name = f"capture/control/layer40-rejection-operands-rank{rank}.json"
        path = root / name
        check(0 < path.stat().st_size <= 4096 and path.stat().st_mode & 0o077 == 0,
              "rejected operands exceed capture scope")
        actual = json.loads(path.read_bytes())
        check((actual["rank"], actual["position"], actual["layer"]) == (rank, 24, 40),
              "unexpected serial witness")
        check(set(actual["conv"]) == {"history", "current", "weight"}
              and set(actual["rec"]) == {"entry_state", "a", "b", "A_log", "dt_bias"},
              "incomplete rejected operand inventory")
        changed = {
            key for section in ("conv", "rec") for key, digest in actual[section].items()
            if references[rank][section][key] != digest
        }
        check(changed == EXPECTED == set(current["mismatch"]), "unexpected operand mismatch")
        if check_tensors:
            import torch
            from hashlib import sha256

            tensor_path = path.with_name(f"layer40-serial-operands-rank{rank}.pt")
            meta = tensor_path.stat()
            check(0 < meta.st_size <= 2 * 1024**2 + 65536 and meta.st_mode & 0o077 == 0,
                  "private tensor file exceeds capture scope")
            values = torch.load(tensor_path, weights_only=True, map_location="cpu")
            expected = actual["conv"] | actual["rec"]
            check(set(values) == set(expected), "incomplete private tensor inventory")
            for key, value in values.items():
                digest = sha256(value.contiguous().view(torch.uint8).numpy()).hexdigest()
                check(digest == expected[key], f"private {key} bytes drifted")
        results.append(actual)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("--check-tensors", action="store_true")
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
