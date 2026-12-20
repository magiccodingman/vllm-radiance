"""Generate a fresh prepared-head certificate from a serial held-out capture."""

import argparse
from io import BytesIO
import json
from pathlib import Path

from safetensors import safe_open
import torch

from assess_grouped_hc_down_exact import private_bytes
from replay_lm_head_reference import certify_head_pair, sha


def read(path):
    return json.loads(path.read_text())


def certify(run, checkpoint):
    if (run / "exit-status.txt").read_text().strip() != "0":
        raise ValueError("Held-out stock control did not restore its serving stack")
    stream = read(run / "restored-stream.json")
    if not stream["done"] or stream["content_chunks"] < 1 or stream["finish_events"] != 1:
        raise ValueError("Held-out stock stream restoration did not pass")
    raw = read(run / "mode-results.json")
    if raw["mode"] != "target-only" or raw["committed"] != 16:
        raise ValueError("Expected a complete target-only forced control")
    row = raw["rows"][1]
    root = run / "observer/forced-mode"
    stock, certificate = [], {}
    name = "lm_head.weight"
    index = read(checkpoint / "model.safetensors.index.json")
    config = read(checkpoint / "config.json")
    vocab = config.get("text_config", config)["vocab_size"]
    with safe_open(checkpoint / index["weight_map"][name], framework="pt", device="cpu") as source:
        for rank in (0, 1):
            head = read(root / f"first-decode-head-rank-{rank}.json")
            decoder = read(root / f"first-decode-rank-{rank}.json")
            identity = {k: v for k, v in head.items() if k != "boundaries"}
            expected = dict(rank=rank, position=row["position"], native_rows=1, index=0,
                            history_sha256=raw["history_sha256"])
            if identity != expected or {k: v for k, v in decoder.items() if k != "boundaries"} != expected:
                raise ValueError("Held-out precursor lost native history or rank identity")
            if decoder["boundaries"]["final.sample"] != head["boundaries"]["head.input"]:
                raise ValueError("Held-out head input differs from the selected final row")
            blob = private_bytes(root / f"first-decode-operands-rank-{rank}.pt", 512 * 1024)
            frame = torch.load(BytesIO(blob), weights_only=True, map_location="cpu")
            if set(frame) != {"hidden", "local", "weight_sha256"}:
                raise ValueError("Unexpected held-out frame schema")
            for kind, label in (("hidden", "head.input"), ("local", "head.local")):
                value, fingerprint = frame[kind], head["boundaries"][label]
                if (sha(value) != fingerprint["sha256"] or list(value.shape) != [1, *fingerprint["shape"]]
                        or str(value.dtype) != fingerprint["dtype"]):
                    raise ValueError("Held-out operand does not match its live fingerprint")
            _, result = certify_head_pair(source.get_slice(name), rank, frame, frame)
            certificate[rank] = {k: result[k] for k in (
                "input_sha256", "weight_sha256", "reference_sha256", "certified_words", "solo",
            )}
            stock.append(frame["local"].flatten())
    if sha(torch.cat(stock)[:vocab]) != row["sha256"]:
        raise ValueError("Held-out rank-local results do not assemble to the pre-sampling logits")
    return dict(run=run.name, history_sha256=raw["history_sha256"], position=row["position"],
                vocab_size=vocab, ranks=certificate, rank_assembly_matches_raw_logits=True,
                restored_stream=stream, raw_control=raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(certify(args.run, args.checkpoint), indent=2))
