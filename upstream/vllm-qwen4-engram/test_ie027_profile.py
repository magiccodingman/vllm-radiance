"""Render only. No service creation, GPU access or live host paths required."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FILES = [ROOT / "docker-compose.qwen4.example.yml",
         ROOT / "docker-compose.qwen4.dflash2.example.yml",
         HERE / "compose.ie027.yml", HERE / "compose.ie027-group4.yml"]


def fingerprint(service):
    # Compare the complete execution configuration apart from project naming
    # and host-specific paths, which must be checked by live admission.
    service = dict(service)
    for key in ("networks", "container_name"):
        service.pop(key, None)
    service["volumes"] = sorted(
        (v["type"], v["target"], v.get("read_only", False)) for v in service["volumes"]
    )
    return hashlib.sha256(json.dumps(service, sort_keys=True).encode()).hexdigest()


class ProfileTest(unittest.TestCase):
    def test_owner_canary(self):
        spec = importlib.util.spec_from_file_location("candidate", HERE / "ie027/render_candidate.py")
        candidate = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(candidate)
        config = candidate.render()
        self.assertEqual(config["name"], "radiance-ie027-rc1")
        self.assertEqual(config["networks"], {
            "default": {"external": True, "name": "q4-restart-zk3klksjparent_default"}
        })
        self.assertEqual(config["volumes"], {"qwen4-cache": {}})
        service = config["services"]["qwen4"]
        self.assertEqual(service["ports"][0]["host_ip"], "127.0.0.1")
        self.assertEqual(service["ports"][0]["published"], "18746")
        self.assertIn("--served-model-name=qwen4-dev", service["command"])
        self.assertEqual(service["pull_policy"], "never")
        self.assertNotIn("container_name", service)
        for mount in service["volumes"]:
            if mount["type"] == "bind":
                self.assertTrue(mount["read_only"])
                self.assertIs(mount["bind"]["create_host_path"], False)
        service["ports"][0]["host_ip"] = "0.0.0.0"
        with self.assertRaises(ValueError):
            candidate.verify_service(service)
        service["ports"][0]["host_ip"] = "127.0.0.1"
        service["environment"].pop("RADIANCE_QSA_STABLE_TIES")
        with self.assertRaises(ValueError):
            candidate.verify_service(service)

    def test_archived_client_profile(self):
        # R106 includes the actual host paths and mount flags. Render only.
        cmd = ["docker", "compose", "--env-file", str(HERE / "ie027/ai-deploy.env.example"),
               "-p", "ie027-review"]
        for path in FILES + [HERE / f"compose.ie027-{name}.yml" for name in (
                "grammar", "mixed", "target-draw", "shared-stream", "period", "four-core", "joint")]:
            cmd.extend(["-f", str(path)])
        env = {k: os.environ[k] for k in ("PATH", "HOME")}
        out = subprocess.check_output(cmd + ["config", "--format", "json"], env=env)
        service = json.loads(out)["services"]["qwen4"]
        self.assertIn("--served-model-name=qwen4-dev", service["command"])
        service.pop("container_name", None)
        service["volumes"].sort(key=lambda v: v["target"])
        for mount in service["volumes"]:
            # Compose versions omit or serialize the explicit false value.
            if mount["type"] == "bind":
                self.assertIs(mount["bind"].pop("create_host_path", False), False)
        digest = hashlib.sha256(json.dumps(service, sort_keys=True).encode()).hexdigest()
        self.assertEqual(digest, "96e4ee315376ced12b317cd1765034ae34deef3c4280b24392415d0ac88618bc")

    def test_measured_profile(self):
        env = dict(PATH=os.environ["PATH"], HOME=os.environ["HOME"],
                   QWEN4_RENDER0="/dev/dri/renderD128", QWEN4_RENDER1="/dev/dri/renderD129",
                   QWEN4_IMAGE="unused", QWEN4_ENGRAM_CONFIG="{}",
                   QWEN4_MODEL_DIR="/fixture/target", QWEN4_DFLASH2_DRAFT_DIR="/fixture/draft",
                   QWEN4_SECCOMP_PROFILE="/fixture/engram.json")
        cmd = ["docker", "compose", "--env-file", "/dev/null", "-p", "ie027-review"]
        for path in FILES:
            cmd.extend(["-f", str(path)])
        out = subprocess.check_output(cmd + ["config", "--format", "json"], env=env)
        service = json.loads(out)["services"]["qwen4"]
        mounts = {v["target"]: v for v in service["volumes"]}
        for target, source in (("/model", "/fixture/target"),
                               ("/models/qwen4-dflash2", "/fixture/draft")):
            self.assertEqual(mounts[target]["source"], source)
            self.assertTrue(mounts[target]["read_only"])
            self.assertFalse(mounts[target]["bind"].get("create_host_path", False))
        self.assertEqual(service["security_opt"], ["seccomp=/fixture/engram.json"])
        # ie027-orderpair-dZ4zVj6p, replacing only the seccomp path with
        # the fixture path before hashing the archived service definition.
        self.assertEqual(fingerprint(service), "499843a7549fbfddca6375c7443b3d06c96903607f5b8ce36ebf63de6884c8fd")

        # R12 changes just the image and context. Preserve all other fields.
        env["IE027_RESEARCH_CONTEXT"] = "131072"
        cmd.extend(["-f", str(HERE / "compose.ie027-grammar.yml")])
        out = subprocess.check_output(cmd + ["config", "--format", "json"], env=env)
        long_service = json.loads(out)["services"]["qwen4"]
        service["image"] = "sha256:ff59bd7576ae7edf0c722c441f4a344735599c2dd8e59277c92418ad6200c97e"
        args = service["command"]
        args[args.index("--max-model-len=32768")] = "--max-model-len=131072"
        self.assertEqual(long_service, service)

        cmd.extend(["-f", str(HERE / "compose.ie027-mixed.yml")])
        out = subprocess.check_output(cmd + ["config", "--format", "json"], env=env)
        service["image"] = "sha256:04d072795901af0d4548453c1d1e526c88913daea657d729b7f3e2461bf82e29"
        service["environment"].update(RADIANCE_GDN_NORM4="1", RADIANCE_MIXED4="1")
        self.assertEqual(json.loads(out)["services"]["qwen4"], service)

        cmd.extend(["-f", str(HERE / "compose.ie027-target-draw.yml")])
        out = subprocess.check_output(cmd + ["config", "--format", "json"], env=env)
        service["image"] = "sha256:69627fa234b68370ecbcd345c2c13cf822a12191bdeb134f94561e8cc423d1fe"
        service["environment"]["RADIANCE_TARGET_DRAW"] = "1"
        self.assertEqual(json.loads(out)["services"]["qwen4"], service)

        self.assertNotIn("VLLM_DISABLE_SHARED_EXPERTS_STREAM", service["environment"])
        cmd.extend(["-f", str(HERE / "compose.ie027-shared-stream.yml")])
        out = subprocess.check_output(cmd + ["config", "--format", "json"], env=env)
        service["environment"]["VLLM_DISABLE_SHARED_EXPERTS_STREAM"] = "1"
        self.assertEqual(json.loads(out)["services"]["qwen4"], service)

        cmd.extend(["-f", str(HERE / "compose.ie027-period.yml")])
        out = subprocess.check_output(cmd + ["config", "--format", "json"], env=env)
        period_service = json.loads(out)["services"]["qwen4"]
        self.assertEqual(float(service.pop("cpus")), 4.0)
        service.update(cpu_period=25000, cpu_quota=100000)
        self.assertEqual(period_service, service)

        cmd.extend(["-f", str(HERE / "compose.ie027-four-core.yml")])
        out = subprocess.check_output(cmd + ["config", "--format", "json"], env=env)
        self.assertEqual(json.loads(out)["services"]["qwen4"], {**service, "cpuset": "1-4"})

        cmd.extend(["-f", str(HERE / "compose.ie027-joint.yml")])
        out = subprocess.check_output(cmd + ["config", "--format", "json"], env=env)
        service["image"] = "sha256:5f00c2afaadcc445990fa47dc6e6452c9f40029b0c060adb5425eec14b4498ec"
        final = json.loads(out)["services"]["qwen4"]
        self.assertEqual(final, {**service, "cpuset": "1-4"})
        # R76 ie027-fourverify-1FlGou2L/draft with seccomp path replaced
        # by the fixture path. This independent pin also catches changes
        # accidentally propagated through all incremental expectations.
        self.assertEqual(
            fingerprint(final),
            "5b1bb58fd239aa49883c79a90c3a279840717be1814c24bc90edcaf906e1195b",
        )

        # R162, independent of the R130 HSA experiment. The digest comes
        # from the measured host service normalized as for R76 above.
        self.assertNotIn("DEBUG_HIP_DYNAMIC_QUEUES", final["environment"])
        queue_cmd = cmd + ["-f", str(HERE / "compose.ie027-queue.yml")]
        out = subprocess.check_output(queue_cmd + ["config", "--format", "json"], env=env)
        queue = json.loads(out)["services"]["qwen4"]
        self.assertEqual(
            fingerprint(queue),
            "55b3a70c90d569d134d402dac24ed5e3c74fb077efda67637df75ed90a70b52b",
        )
        self.assertNotIn("RADIANCE_QSA_STABLE_TIES", queue["environment"])
        ties_cmd = queue_cmd + ["-f", str(HERE / "compose.ie027-ties.yml")]
        out = subprocess.check_output(ties_cmd + ["config", "--format", "json"], env=env)
        ties = json.loads(out)["services"]["qwen4"]
        self.assertEqual(ties["environment"].pop("RADIANCE_QSA_STABLE_TIES"), "1")
        self.assertEqual(
            ties.pop("image"),
            "sha256:06c64520c3f4ecb6b6729500dc9f28644c714a7ddb518feaf6cf448667cb9f49",
        )
        self.assertEqual(ties, {k: v for k, v in queue.items() if k != "image"})

        self.assertEqual(queue["environment"].pop("DEBUG_HIP_DYNAMIC_QUEUES"), "0")
        self.assertEqual(
            queue.pop("image"),
            "sha256:261e427d618b8ec7315b0818110f734b84d53b92bc50db37e3430e21863f21a6",
        )
        self.assertEqual(queue, {k: v for k, v in final.items() if k != "image"})

        self.assertNotIn("HSA_TOOLS_DISABLE_REGISTER", final["environment"])
        cmd.extend(["-f", str(HERE / "compose.ie027-hsa.yml")])
        out = subprocess.check_output(cmd + ["config", "--format", "json"], env=env)
        override = json.loads(out)["services"]["qwen4"]
        self.assertEqual(override["environment"].pop("HSA_TOOLS_DISABLE_REGISTER"), "1")
        self.assertEqual(override, final)


if __name__ == "__main__":
    unittest.main()
