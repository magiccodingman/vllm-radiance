"""Check token identity, exact scored duplication and long overlaps across splits."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TARGETS = {"screen": 8192, "confirm": 8192, "fresh": 24576}


def windows(raw, width):
    return {raw[i : i + 4 * width] for i in range(0, len(raw) - 4 * width + 1, 4)}


def main():
    seen = {}
    evidence = {}
    for name in ("calibration", "development", "heldout", *TARGETS):
        path = (
            ROOT / "calibration" / "inputs"
            if name == "calibration"
            else ROOT / "evaluation" / name
        )
        raw = (path / "expected.i32").read_bytes()
        ids = np.frombuffer(raw, dtype="<i4")
        assert int(ids.min()) >= 0 and int(ids.max()) < 202048
        grams = windows(raw, 32)
        overlaps = {other: len(grams & past) for other, past in seen.items()}
        stats = {
            "tokens": len(ids),
            "token_sha256": hashlib.sha256(raw).hexdigest(),
            "shared_32_token_sequences": overlaps,
        }
        if name in TARGETS:
            records = [
                json.loads(line)
                for line in (path / "kld.jsonl").read_text().splitlines()
            ]
            assert len(records) * 512 == TARGETS[name]
            cursor = 0
            private = set()
            for row in records:
                end = cursor + row["score_from"] + 513
                scored = raw[(end - 512) * 4 : end * 4]
                assert len(scored) == 2048
                assert scored not in private
                private.add(scored)
                cursor = end
            assert cursor == len(ids)
            stats["scored"] = TARGETS[name]
            stats["records"] = len(records)
            stats["prompts_sha256"] = hashlib.sha256(
                (path / "kld.jsonl").read_bytes()
            ).hexdigest()
            if any(overlaps.values()):
                raise ValueError((name, overlaps))
        seen[name] = grams
        evidence[name] = stats
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
