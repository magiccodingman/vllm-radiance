"""Authenticate the one new layer-two verifier packet against original and fresh independent observations."""

from copy import deepcopy
import json
from pathlib import Path
import torch
from assess_qwen38_conv_arithmetic import digest
from assess_qwen38_position15 import read, view_at
from prepare_qwen38_position15_window import checksum


def qualify(
    root,
    *,
    manifest_sha="4efef53fdbd84a67b912630089c23b226001fd22c46ceb9b30644f143d5c1af4",
):
    root = root.resolve()
    old = root.parent / "ie026-q38-familyconv-mtp-aaShkUFM"
    cap = root / "capture/mtp"
    prior = old / "capture/mtp"
    mf = root / "target/inputs.sha256"
    stream = json.loads((root / "restored-stream.json").read_bytes())
    if (
        checksum(mf) != manifest_sha
        or (root / "exit-status.txt").read_text().strip() != "0"
        or (root / "watchdog-stop").exists()
        or not stream["done"]
        or stream["finish_events"] != 1
        or stream["content_chunks"] < 1
        or read(root / "mtp.json") != read(old / "mtp.json")
        or (cap / "position15-enabled").exists()
    ):
        raise ValueError("terminal or first-ordinal wire drift")
    for ln in mf.read_text().splitlines():
        h, p = ln.split("  ", 1)
        if checksum(Path(p)) != h:
            raise ValueError("sealed input drift")
    out = []
    for rank in (0, 1):
        for kind in ("rank", "layer1-rank", "layers-rank", "gdn0-rank"):
            name = f"{kind}{rank}.jsonl"
            events = deepcopy(read(cap / name))
            if kind == "gdn0-rank":
                f = view_at(events, 15)
                if (f["rank"], f["step"], f["positions"]) != (rank, 1, [14, 15]):
                    raise ValueError("wrong verifier packet")
                entry = f["states"].pop("layer2_verifier_entry")
                exit_ = f["states"].pop("layer2_verifier_exit")
                consumer = f["states"].pop("layer2_core_consumer")
            if events != read(prior / name):
                raise ValueError("historical numerical transcript drift")
        p = cap / f"rec15-layer2-mtp-rank{rank}.pt"
        if (
            p.is_symlink()
            or p.stat().st_mode & 0o077
            or not 0 < p.stat().st_size < 8 * 1024**2 + 65536
        ):
            raise ValueError("private capture outside bounds")
        sample = torch.load(p, map_location="cpu", weights_only=True)
        v = sample["values"]
        slots = list(sample["slots"])
        if (
            (
                sample["rank"],
                sample["position"],
                sample["mode"],
                sample["layer"],
                sample["gated"],
            )
            != (rank, 15, "mtp", 2, False)
            or len(slots) != 4
            or len(set(slots)) != 4
            or not all(i > 0 for i in slots)
        ):
            raise ValueError("wrong role or state layout")
        qkv = [digest(v[k][1]) for k in ("q", "k", "v")]
        frozen = torch.load(
            prior / f"conv-l2-rank{rank}-pos15.pt",
            map_location="cpu",
            weights_only=True,
        )
        if (
            qkv != [digest(x) for x in frozen["qkv"]]
            or entry
            != {
                "slot": slots[0],
                "accepted": 1,
                "offset": 1,
                "packet": digest(v["packet_entry"]),
                "qkv": qkv,
                "a": digest(v["a"]),
                "b": digest(v["b"]),
            }
            or exit_
            != {
                "slots": slots,
                "effective": digest(v["entry_state"]),
                "next": digest(v["next_state"]),
                "core": digest(v["native_output"][1]),
            }
            or consumer != exit_["core"]
        ):
            raise ValueError("independent operation, slot or consumer binding failed")
        out.append({k: digest(x.reshape(-1)) for k, x in v.items()})
    if len(list(cap.glob("rec15-layer2-*.pt"))) != 2:
        raise ValueError("unexpected raw packets")
    return out
