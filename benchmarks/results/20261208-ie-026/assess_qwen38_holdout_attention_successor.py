"""Grade a matched passive full-attention capture on the position-12 witness."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from assess_qwen38_decoder_prefix import normalized_frame, read_frames
from assess_qwen38_holdout_decoder import require

SITES = ("qkv", "core", "output")


def assess(root, serial, verifier, layer, *, paged_shadow=False):
    require((root / "exit-status.txt").read_text().strip() == "0"
            and not (root / "watchdog-stop").exists(), "guarded observer run failed")
    stream = json.loads((root / "restored-stream.json").read_bytes())
    require(stream["done"] and stream["finish_events"] == 1 and stream["content_chunks"] > 0,
            "experimental endpoint did not restore")
    arms = (("control", serial, [12]), ("mtp", verifier, [12, 13, 14, 15]))
    for mode, frozen, _ in arms:
        wire = f"{mode}.json"
        require((root / wire).read_bytes() == (frozen / wire).read_bytes(), f"{mode} wire changed")
    ranks = []
    for rank in (0, 1):
        sites, traces, hashes = {}, {}, {}
        for mode, frozen, packet in arms:
            folder = root / "capture" / mode
            for name in (f"rank{rank}.jsonl", f"layers-rank{rank}.jsonl"):
                require((folder / name).read_bytes() == (frozen / "capture" / mode / name).read_bytes(),
                        f"{mode} frozen trace changed: {name}")
            filename = folder / f"attention12-layer{layer}-rank{rank}.jsonl"
            payload = filename.read_bytes()
            require(0 < len(payload) <= 8192, "unexpected passive attention receipt size")
            row = json.loads(payload)
            require((row["rank"], row["role"], row["packet"]) == (rank, mode, packet),
                    "attention receipt has wrong rank or packet")
            sites[mode] = row["stages"]
            require(tuple(sites[mode]) == SITES and all(
                {"inputs", "output"} <= stages.keys() for stages in sites[mode].values()),
                "attention trace missed a stage")
            cache = sites[mode]["core"]["cache"]
            require(cache["length"] == 13 and len(cache["scales"]) == 2,
                    "attention cache trace has wrong logical extent")
            traces[mode] = normalized_frame(read_frames(root, mode, rank)[1], 12)["layers"]
            hashes[mode] = sha256(payload).hexdigest()
        a, b = (traces[mode] for mode in ("control", "mtp"))
        require(list(a) == list(b) == list(range(64)), "decoder inventory changed")
        require(next((i for i in a if a[i] != b[i]), None) == layer,
                "first decoder mismatch moved")
        a, b = (sites[mode] for mode in ("control", "mtp"))
        comparison = dict(rank=rank, attention={site: {field: a[site][field] == b[site][field]
                          for field in ("inputs", "output")} for site in SITES},
                          cache={field: a["core"]["cache"][field] == b["core"]["cache"][field]
                                 for field in ("keys", "values", "scales")},
                          capture_sha256=hashes)
        if paged_shadow:
            require(comparison["attention"]["core"]["inputs"] and all(comparison["cache"].values()),
                    "paged shadow inputs or logical cache differ")
            shadow = b["core"].get("paged")
            require(shadow is not None, "missing paged shadow")
            comparison["paged_shadow"] = dict(matches_serial=shadow == a["core"]["output"],
                                               matches_verifier=shadow == b["core"]["output"])
        ranks.append(comparison)
    return dict(run=root.name, serial_reference=serial.name, verifier_reference=verifier.name,
                layer=layer, position=12, observer_fidelity=True, restored_stream=stream, ranks=ranks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "serial", "verifier"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--paged-shadow", action="store_true")
    print(json.dumps(assess(**vars(parser.parse_args())), indent=2))
