"""Print an observed server YAML and verify the bundle plus private plugins before use."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
TP2 = ("tp2-lora", "tp2-lora-draft")


def runtime_pin(variant):
    if variant in TP2:
        return json.loads((root / "evidence/tp2.json").read_text())[
            "instrumented_binary_sha256"
        ]
    return json.loads((root / "evidence/lora.json").read_text())[
        "instrumented_binary_sha256"
    ]


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_config(name, variant):
    if variant == "lora":
        return (root / "profiles/lora.yaml").read_text()
    return (root / "profiles" / f"{name}-{variant}.yaml").read_text()


def verify_adapter(folder):
    receipt = json.loads((root / "evidence/lora.json").read_text())
    if json.loads((folder / "adapter_config.json").read_text()) != receipt["config"]:
        raise SystemExit(
            "Adapter config differs from the measured step-51 configuration"
        )
    if digest(folder / "adapter_model.safetensors") != receipt["adapter_sha256"]:
        raise SystemExit("Adapter weights differ from the measured step-51 checkpoint")


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("name", choices=["bf16", "iq8r", "fp8"])
    a.add_argument("variant", choices=["target", "draft", "lora", "throughput", *TP2])
    a.add_argument("bundle", type=Path)
    a.add_argument("plugins", type=Path)
    a.add_argument("--adapter", type=Path, help="Measured step-51 PEFT directory")
    a.add_argument(
        "--runtime", type=Path, help="Private LoRA-enabled Radiance executable"
    )
    a.add_argument(
        "--allow-rebuild",
        action="store_true",
        help="Explicitly test a different LoRA binary",
    )
    o = a.parse_args()
    if o.variant in TP2 and o.name != "iq8r":
        a.error("TP2 research profiles require IQ8R")
    if o.variant == "throughput" and o.name != "iq8r":
        a.error("throughput requires IQ8R")
    if o.variant in ("lora", *TP2):
        if not o.adapter or not o.runtime or not o.runtime.is_file():
            a.error("lora requires --adapter DIR and --runtime FILE (see LORA.md)")
        verify_adapter(o.adapter)
        if not os.access(o.runtime, os.X_OK):
            a.error("LoRA runtime must be executable")
        expected = runtime_pin(o.variant)
        if not o.allow_rebuild and digest(o.runtime) != expected:
            a.error(
                "Unmeasured runtime. Use --allow-rebuild only for isolated testing."
            )
    elif o.adapter or o.runtime or o.allow_rebuild:
        a.error("--adapter and --runtime require a LoRA profile")
    if (
        digest(o.bundle)
        != json.loads((root / "evidence" / f"{o.name}.json").read_text())["sha256"]
    ):
        raise SystemExit("Wrong bundle for this profile")
    for so, h in json.loads((root / "evidence/plugins.json").read_text()).items():
        if so == "nbscale.so" and o.name != "fp8":
            continue
        if digest(o.plugins / so) != h:
            raise SystemExit(
                f"Plugin mismatch {so}. Qualify a new build before updating its receipt."
            )
        folder = "architectures" if so == "llama_fp8.so" else "kernels"
        print(
            f"{(o.plugins / so).resolve()}:/opt/radiance/share/radiance/{folder}/{so}:ro",
            file=sys.stderr,
        )
    print(f"{o.bundle.resolve()}:/models/nanbeige.rad:ro", file=sys.stderr)
    if o.variant in ("lora", *TP2):
        print(f"{o.adapter.resolve()}:/adapters/cr020-003:ro", file=sys.stderr)
        print(f"{o.runtime.resolve()}:/opt/radiance/bin/radiance:ro", file=sys.stderr)
    print(load_config(o.name, o.variant), end="")


if __name__ == "__main__":
    main()
