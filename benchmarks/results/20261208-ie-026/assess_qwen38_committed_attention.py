"""Compare matched layer-three attention stages at the committed row."""

import argparse
import hashlib
import json
from pathlib import Path

from stage_qwen38_committed_attention import SOURCES

STAGES = ("qkv", "core", "output")


def require(value, message):
    if not value:
        raise ValueError(message)


def json_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def verify_lane(campaign, role, source=None):
    root = campaign.with_name(f"{campaign.name}-{role}")
    manifest = root / "target/inputs.sha256"
    expected = (campaign / f"{role}.manifest").read_text().strip()
    require(hashlib.sha256(manifest.read_bytes()).hexdigest() == expected, "manifest")
    for line in manifest.read_text().splitlines():
        checksum, name = line.split("  ", 1)
        require(hashlib.sha256(Path(name).read_bytes()).hexdigest() == checksum, name)
    stream = json.loads((root / "restored-stream.json").read_bytes())
    require(stream["done"] and stream["finish_events"] == 1 and stream["content_chunks"] > 0,
            "endpoint restoration")
    prior = source or root.parent / SOURCES[role][0]
    controls = json_lines(root / f"{role}.json")
    frozen = json_lines(prior / f"{role}.json")
    require(controls == frozen, "frozen wire receipts changed")
    status = (root / "exit-status.txt").read_text().strip()
    require(status == ("1" if role == "control" else "0"), "unexpected worker exit")
    require(not (root / "watchdog-stop").exists(), "host watchdog aborted worker")
    return root


def read_stage(root, role, rank, start=17, *, layer=None):
    suffix = f"-layer{layer}" if layer is not None else ""
    path = root / f"capture/{role}/attention{start}{suffix}-rank{rank}.jsonl"
    rows = json_lines(path)
    require(rows and len(rows) <= 4 and all(row == rows[0] for row in rows), "unstable stage receipts")
    row = rows[0]
    require(
        row["role"] == role
        and row["rank"] == rank
        and row["packet"] == ([start] if role == "control" else list(range(start, start + 4)))
        and tuple(row["stages"]) == STAGES,
        "unbound stage row",
    )
    return row["stages"]


def grade(campaign, reference_campaign=None, start=17, control_source=None, verifier_source=None):
    require(start == 17 or (control_source is not None and verifier_source is not None),
            "successor probe requires both frozen lanes")
    control = verify_lane(campaign, "control", control_source)
    verifier = verify_lane(campaign, "mtp", verifier_source)
    report = []
    for rank in (0, 1):
        prior = verifier_source or campaign.parent / SOURCES["mtp"][0]
        rollover = f"capture/mtp/rollover-rank{rank}.jsonl"
        require(json_lines(verifier / rollover) == json_lines(prior / rollover),
                "verifier rollover fidelity")
        a, b = read_stage(control, "control", rank, start), read_stage(verifier, "mtp", rank, start)
        rejection = json.loads(
            (control / f"capture/control/rejected-band-rank{rank}.json").read_bytes()
        )
        require(
            (rejection["position"], rejection["layer"], rejection["rank"])
            == (start, 4, rank)
            and rejection["mismatch"] == ["current", "a", "b"],
            "first live GDN rejection changed",
        )
        prior_reject = json.loads(
            ((control_source or campaign.parent / SOURCES["control"][0])
             / f"capture/control/rejected-band-rank{rank}.json").read_bytes()
        )
        require(
            {k: v for k, v in rejection.items() if k != "request"}
            == {k: v for k, v in prior_reject.items() if k != "request"},
            "serial rejection fidelity",
        )
        stages = {
            name: {part: a[name][part] == b[name][part] for part in ("inputs", "output")}
            for name in STAGES
        }
        if reference_campaign is not None:
            for role, observed in (("control", a), ("mtp", b)):
                root = reference_campaign.with_name(f"{reference_campaign.name}-{role}")
                frozen = read_stage(root, role, rank)
                require(
                    {
                        site: {key: observed[site][key] for key in ("inputs", "output")}
                        for site in STAGES
                    } == frozen,
                    f"cache replay altered the passive attention receipts: {role}, rank {rank}",
                )
        result = dict(rank=rank, stages=stages)
        if "cache" in a["core"] or "cache" in b["core"]:
            require(reference_campaign is not None or start != 17,
                    "position-17 cache replay requires frozen passive receipts")
            require(stages["core"]["inputs"], "cache comparison requires matched core inputs")
            result["fp8_cache"] = {
                field: a["core"]["cache"][field] == b["core"]["cache"][field]
                for field in ("length", "scales", "keys", "values")
            }
            result["paged_replay"] = {
                "serial_reproduces_stock": a["core"]["paged"] == a["core"]["output"],
                "verifier_matches_serial_stock": b["core"]["paged"] == a["core"]["output"],
                "verifier_differs_from_stock": b["core"]["paged"] != b["core"]["output"],
            }
        report.append(result)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--reference-campaign", type=Path)
    parser.add_argument("--start", type=int, choices=(17, 21), default=17)
    parser.add_argument("--control-source", type=Path)
    parser.add_argument("--verifier-source", type=Path)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
