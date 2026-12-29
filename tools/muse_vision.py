"""Muse IQR 2.14 vision startup policy. No hardware access."""

import argparse
import json
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REFRESH = {
    "muse-int4-iq2r-l-v4": "3db0e455d78ae9a31b4d83113eda4996f906617f9c8f2f3a7086688adcbc26c2",
    "muse-int4-iq2r-v4": "684084694969eda354c86343c225c4c5426e04fdd78b880294dbf8e4cf81d53e",
    "muse-int4-iq3r-l-v4": "3ddb83b9c1f89cbbbee4dcc2402e483aeac3c856334b530acdbf67e3b2330847",
    "muse-int4-iq3r-s-v4": "73c4652f36d9a37f9f1f03f3a611570c8c8edc0203b6244b305409cb88061268",
    "muse-int4-iq3r-v4": "680b68d8a7c811e133401434771a7da5c9bec69bad849be355dc6cd5ccfdc8cb",
    "muse-int4-iq4r-v4": "0a5bdb87b6f94a9201601771944881784944a1f34eb1fbec763eb66fad3a4e45",
}
VISION = {
    **REFRESH,
    "muse-int4-efficient-vision": "9b44b2ec587b90e417ac1b0031e75bc3eb4d153bede0e2b8a766abf6f276a393",
    "muse-int4-efficient-trial535-vision": "acfa87287b5dfd0ab2463330fb12438ba5db27d002fdd8b5bb5de94c6aa74085",
}
HOLD = "RADIANCE_TOWER_DISK_HOLD_MS"


def configure(settings, overrides):
    placement = overrides.get("vision-tower-placement", "disk")
    if set(overrides) - {"vision-tower-placement"} or placement not in (
        "disk",
        "vram",
        "ram",
    ):
        raise ValueError("vision supports only vision-tower-placement=disk|ram|vram")
    env = {}
    if placement == "disk":
        hold = os.environ.get(HOLD, "300000")
        if not hold.isascii() or not hold.isdigit() or int(hold) > 2147483647:
            raise ValueError("invalid disk tower retention in milliseconds")
        env[HOLD] = hold
    settings.update(
        {
            "vision-tower-placement": placement,
            "mm-max-patches": 4096,
            "max-model-len": 262144,
            "max-num-seqs": 4,
            "prefix-cache-mib": 1024,
            "checkpoint-slots": 8,
            "checkpoint-policy": "tip-only",
            "kv-streaming": "off",
        }
    )
    return env


def render(tp, fleet, placement):
    basis = json.loads((ROOT / "upstream/standalone-214/profile.json").read_text())
    cfg = yaml.safe_load(basis["tp"][str(tp)]["config"])
    model = cfg["models"]["muse15"]
    env = configure(model, {"vision-tower-placement": placement})
    if fleet:
        model.update(flex=True, preload=True)
        cfg["models"]["trial535"] = dict(
            model, model="/models/trial535.rad", preload=False
        )
        cfg["scheduler"] = {"max-in-flight": 4, "warm-up": True, "load-timeout": "300s"}
    return cfg, env


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate a vision-only startup directory for the pinned Muse IQR artifacts."
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--tp", required=True, type=int, choices=(1, 2))
    parser.add_argument("--fleet", action="store_true")
    parser.add_argument("--placement", default="disk", choices=("disk", "ram", "vram"))
    args = parser.parse_args()
    cfg, env = render(args.tp, args.fleet, args.placement)
    args.output.mkdir()
    (args.output / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (args.output / "tower.env").write_text(
        "".join(f"{k}={v}\n" for k, v in env.items())
    )
