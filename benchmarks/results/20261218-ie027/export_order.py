"""Export the fixed cold, short natural captures to verify_outputs.py locally."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from summarize_natural import panel

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
source = (args.root / "gate/capture_grouped_mixed.py").read_bytes()
if sha256(source).hexdigest() != "27eef7af04adabce622dc9330e2fd2d8a51c99dbd6480e445f37e7d6b58287fa":
    raise ValueError("cannot infer request parameters from unknown capture client")
raw = args.output / "raw"
raw.mkdir(parents=True, exist_ok=False)
for mode in ("solo", "peeronly", "first", "second", "grouped"):
    roles = {"solo": ["focal"], "peeronly": ["peer"], "first": ["peer", "focal"]}.get(mode, ["focal", "peer"])
    panels = [panel(args.root / "parameter", mode, role) for role in roles]
    for i, rows in enumerate(zip(*panels, strict=True)):
        prompts = [r["prompt_token_ids"] for r in rows]
        data = dict(temperature=0, seed=20260823, prompts=prompts, input_lens=list(map(len, prompts)),
                    generated_texts=[r["text"] for r in rows], output_lens=[len(r["token_ids"]) for r in rows],
                    completed=len(rows), failed=0)
        (raw / f"{mode}-{i}.json").write_text(json.dumps(data))
