"""Render the IE-027 ai-deploy canary to stdout. Never create a service."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROFILE = json.loads((HERE / "candidate.json").read_text())


def verify_service(service):
    """Compare the actual R173 service, ignoring the per-run container name."""
    check = json.loads(json.dumps(service))
    check.pop("container_name", None)
    check["volumes"] = sorted(check["volumes"], key=lambda v: v["target"])
    for mount in check["volumes"]:
        if mount["type"] == "bind":
            # Compose may omit the explicit false setting.
            if mount.get("bind", {}).get("create_host_path", False) is not False:
                raise ValueError("Unexpected host path creation")
            mount.setdefault("bind", {}).pop("create_host_path", None)
    digest = hashlib.sha256(json.dumps(check, sort_keys=True).encode()).hexdigest()
    if digest != PROFILE["r173_service_sha256"] or check["image"] != PROFILE["image"]:
        raise ValueError("Service differs from the measured R173 configuration")


def render():
    args = ["docker", "compose", "--env-file", str(HERE / "ai-deploy.env.example"),
            "-p", PROFILE["project"]]
    for path in PROFILE["overlays"]:
        args.extend(["-f", str(ROOT / path)])
    env = {key: os.environ[key] for key in ("PATH", "HOME")}
    data = json.loads(subprocess.check_output(args + ["config", "--format", "json"], env=env))
    if set(data["services"]) != {"qwen4"} or set(data["volumes"]) != {"qwen4-cache"}:
        raise ValueError("Unexpected service or volume")
    service = data["services"]["qwen4"]
    verify_service(service)
    # Preserve both read-only binds without creating missing directories.
    for mount in service["volumes"]:
        if mount["type"] == "bind":
            mount.setdefault("bind", {})["create_host_path"] = False
    return {
        "name": PROFILE["project"],
        "services": {"qwen4": service},
        "networks": {"default": {"external": True, "name": PROFILE["existing_network"]}},
        "volumes": {"qwen4-cache": {}},
    }


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
