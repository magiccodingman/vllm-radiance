"""Bind the verified host profile to the digest emitted by this release build."""
import json
from pathlib import Path
import re
import sys


def bind(config, metadata, revision):
    digest = metadata["containerimage.digest"]
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise ValueError("Expected immutable registry digest")
    labels = metadata["image.config"]["Labels"]
    if labels["org.opencontainers.image.revision"] != revision:
        raise ValueError("Wrong release revision")
    service = config["services"]["qwen4"]
    if labels["io.radiance.reference"] != service["image"]:
        raise ValueError("Wrong qualification reference")
    service["image"] = "magiccodingman/vllm-radiance@" + digest
    return config


if __name__ == "__main__":
    profile, metadata, revision = sys.argv[1:]
    print(json.dumps(bind(json.loads(Path(profile).read_text()),
                          json.loads(Path(metadata).read_text()), revision), indent=2))
