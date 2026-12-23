"""Render offline 2.13 research inputs. Never inspect hardware, admit, or serve."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml

from prepare import HERE, PIN

ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import performance as perf

NB = HERE.parent / "nanbeige43"


def cases():
    for tp in (1, 2):
        # Minimum declared envelope for offline receipt lookup only.
        h = perf.REG["hardware"]["gfx1201"]
        envelope = dict(MemTotal=h["min_ram_gib"] << 30, cards=[
            dict(arch="gfx1201", pci=f"offline-{i}", bytes=h["min_vram_gib"] << 30)
            for i in range(tp)])
        for name in ("muse-int4-efficient", "muse-int4-efficient-fp8"):
            model = perf.REG["models"][name]
            prof = model["profiles"][tp]
            for route in [*prof["routes"], *prof.get("explicit_routes", {})]:
                r = perf.resolve(name, envelope, route=route)
                plugin = {"combined": "shared-fp8", "original": "packed",
                          "long": "short8"}.get(route, route)
                config = dict(memory=r["memory"], models={"muse15": r["settings"]})
                yield f"{name}-tp{tp}-{route}", config, plugin, model["sha256"]
        digest = json.loads((NB / "evidence/iq8r.json").read_text())["sha256"]
        for draft in (False, True):
            variant = "iq8r-tp2-lora" if tp == 2 else "lora"
            if draft:
                variant = "iq8r-tp2-lora-draft" if tp == 2 else "iq8r-draft"
            cfg = yaml.safe_load((NB / f"profiles/{variant}.yaml").read_text())
            yield f"nanbeige-tp{tp}-{'draft' if draft else 'target'}", cfg, "llama_fp8", digest


def render(folder):
    folder.mkdir()
    plan = {}
    for key, cfg, plugin, model in cases():
        cfg["server"] = {"host": "127.0.0.1", "port": 8000, "api-key-env": "RAD_TRIAL_KEY"}
        settings, = cfg["models"].values()
        if settings["kv-cache-dtype"] != "i8":
            raise ValueError(key)
        if settings["num-speculative-tokens"]:
            settings.update({"draft-hybrid": "off", "draft-depth": "fixed",
                             "draft-verify": "token", "draft-coupling": "off"})
        for adapter in (False, True):
            if adapter and plugin not in ("llama_fp8", "shared"):
                continue
            for k in ("max-loras", "max-lora-rank", "lora-target-modules"):
                settings.pop(k, None)
            if adapter:
                settings.update({"max-loras": 2, "max-lora-rank": 8,
                                 "lora-target-modules": "q_proj,v_proj"})
            filename = key + ("-slots" if adapter else "") + ".yaml"
            data = yaml.safe_dump(cfg, sort_keys=False).encode()
            (folder / filename).write_bytes(data)
            plan[filename] = dict(configuration_sha256=hashlib.sha256(data).hexdigest(),
                                  architecture=plugin + ".so", model_sha256=model,
                                  kernel=None if plugin == "llama_fp8" else "grouped.so")
    (folder / "plan.json").write_text(json.dumps(
        dict(pin=PIN, status="unmeasured", launch=False, trials=plan), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    render(parser.parse_args().folder)
