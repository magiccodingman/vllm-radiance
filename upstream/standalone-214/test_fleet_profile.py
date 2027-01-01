import tempfile
import unittest
from pathlib import Path

import yaml

from g32 import fleet_profile as fp


class NativeProfile(unittest.TestCase):
    def test_only_verified_pair(self):
        import json

        pins = json.loads((fp.HERE / "assets.json").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {
                root / "radiance": fp.ENGINE,
                Path("base"): pins["model"],
                Path("trial"): fp.EDITED,
            }
            for name, sha in pins["files"].items():
                if name.startswith("hip/radiance_home/"):
                    files[root / "home" / name.split("/", 2)[2]] = sha
            a = dict(model="base", flex=True, preload=True, tp=2)
            a.update(
                {
                    "tp-wire": "exact",
                    "kv-cache-dtype": "i8",
                    "kv-streaming": "off",
                    "vision-tower-placement": "disk",
                    "mm-max-patches": 4096,
                    "num-speculative-tokens": 15,
                    "draft-short-from": 3,
                    "max-num-seqs": 32,
                    "max-model-len": 262144,
                    "max-num-batched-tokens": 1024,
                    "checkpoint-policy": "tip-only",
                    "checkpoint-slots": 40,
                    "prefix-cache-mib": 30720,
                }
            )
            b = dict(a, model="trial")
            b.update(
                {
                    "max-num-batched-tokens": 4096,
                    "checkpoint-slots": 8,
                    "prefix-cache-mib": 1024,
                }
            )

            def resolve(ram=54 * fp.GIB):
                (root / "fleet.yaml").write_text(
                    yaml.safe_dump(
                        dict(scheduler={"max-in-flight": 32}, models={"x": a, "y": b})
                    )
                )
                return fp.profile(root, ram, files.__getitem__)

            self.assertEqual(resolve()["RAD_MUSE_FLEET_HOST_MIB"], "512")
            a["max-model-len"] = 524288
            with self.assertRaises(ValueError):
                resolve()
            b["max-model-len"] = 524288
            self.assertEqual(resolve()["RAD_MUSE_FLEET_HOST_MIB"], "512")
            with self.assertRaises(ValueError):
                resolve(54 * fp.GIB - 1)
            for key, value in (
                ("flex", False),
                ("model", "base"),
                ("weight-sidecar", "other"),
                ("kv-streaming", "on"),
                ("tp", 1),
                ("max-model-len", 1048576),
            ):
                backup = b.copy()
                b[key] = value
                with self.assertRaises(ValueError):
                    resolve()
                b.clear()
                b.update(backup)
            files[root / "radiance"] = "old"
            with self.assertRaises(ValueError):
                resolve()
