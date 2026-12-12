"""Authenticate matched gate projection operands and compare to FP64 replay."""

import argparse
import json
from pathlib import Path
import subprocess

import torch

from assess_qwen38_committed_attention import json_lines, require
from stage_qwen38_committed_attention import checksum


def load_lane(campaign, role, rank):
    root = campaign.with_name(f"{campaign.name}-{role}")
    path = root / f"capture/{role}/gate17-l14-rank{rank}.pt"
    mode = path.stat()
    require(0 < mode.st_size <= 1024**2 + 65536 and mode.st_mode & 0o077 == 0,
            "gate capture size or permissions")
    row = torch.load(path, map_location="cpu", weights_only=True)
    expected = [17] if role == "control" else [17, 18, 19, 20]
    require((row["rank"], row["role"], row["packet"]) == (rank, role, expected),
            "gate row binding")
    return row


def grade(campaign):
    frozen = {
        "control": "ie026-q38-full-attn-joint-0akvt2tK-target",
        "mtp": "ie026-q38-family17-Off78WDX-mtp",
    }
    for role, prior in frozen.items():
        root = campaign.with_name(f"{campaign.name}-{role}")
        manifest = root / "target/inputs.sha256"
        require(checksum(manifest) == (campaign / f"{role}.manifest").read_text().strip(), "manifest")
        subprocess.run(["sha256sum", "--check", "--quiet", manifest], check=True)
        ref = campaign.parent / prior
        require(json_lines(root / f"{role}.json") == json_lines(ref / f"{role}.json"),
                "frozen wire controls")
        status = (root / "exit-status.txt").read_text().strip()
        stream = json.loads((root / "restored-stream.json").read_bytes())
        require(status == ("0" if role == "mtp" else "1")
                and not (root / "watchdog-stop").exists() and stream["done"]
                and stream["finish_events"] == 1 and stream["content_chunks"] > 0,
                "worker result or endpoint recovery")
        for rank in (0, 1):
            name = f"capture/{role}/rollover-rank{rank}.jsonl"
            require(json_lines(root / name) == json_lines(ref / name), "rollover fingerprint drift")
            if role == "control":
                name = f"capture/control/rejected-band-rank{rank}.json"
                a, b = (json.loads((folder / name).read_bytes()) for folder in (root, ref))
                a.pop("request")
                b.pop("request")
                require(a == b, "changed admission failure")
    report = []
    for rank in (0, 1):
        a, b = (load_lane(campaign, role, rank) for role in ("control", "mtp"))
        require(a["input"].shape[1] == a["weight"].shape[1]
                and all(t.dtype == torch.bfloat16 for x in (a, b)
                        for t in (x["input"], x["weight"], x["output"])),
                "gate tensor descriptor")
        require(torch.equal(a["input"][0].view(torch.int16), b["input"][0].view(torch.int16))
                and torch.equal(a["weight"].view(torch.int16), b["weight"].view(torch.int16)),
                "the focal operands are unequal")
        reference = (a["input"][0].double() @ a["weight"].double().T).to(torch.bfloat16)
        scalar, batched = (row["output"][0].view(torch.int16) for row in (a, b))
        ref = reference.view(torch.int16)
        report.append(dict(rank=rank, input_exact=True, weight_exact=True,
                           stock_differing_columns=(scalar != batched).nonzero().flatten().tolist(),
                           serial_vs_fp64_words=int((scalar != ref).sum()),
                           verifier_vs_fp64_words=int((batched != ref).sum())))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    print(json.dumps(grade(parser.parse_args().campaign), indent=2))
