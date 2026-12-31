import json
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

import performance as p


def hardware(n=2):
    return dict(MemTotal=59<<30, cards=[
        dict(arch="gfx1201", pci=str(i), bytes=31<<30) for i in range(n)])


class Profiles(unittest.TestCase):
    def test_efficient(self):
        from tempfile import TemporaryDirectory
        model = "muse-int4-efficient"
        for suffix, primary, secondary in [("", "shared", "original"), ("-fp8", "combined", "native3")]:
            name = model+suffix
            single = p.resolve(name, hardware(1))
            self.assertEqual(single["status"], "experimental")
            self.assertEqual(single["route"], primary)
            self.assertIn("solo-"+primary+".so", single["required"])
            self.assertIn("muse-auto-core", single["required"])
            preview = p.resolve(name, hardware())
            self.assertEqual(preview["route"], primary)
            self.assertEqual(preview["settings"]["draft-short-from"], 3)
            with self.assertRaises(ValueError):
                p.native(preview)
            with self.assertRaises(ValueError):
                p.resolve(name, hardware(), route="shared" if suffix else "combined")
            with TemporaryDirectory() as tmp, patch.object(p, "identify", return_value=(name,"sha256")):
                assets = Path(tmp)
                pins = p.REG["muse_assets"]
                for key in pins:
                    (assets/key).write_text(key)
                # Exercise fallback independently of the measured binary checks.
                with patch.object(p, "asset_digest", side_effect=lambda path:pins[path.name]):
                    (assets/(primary+".so")).unlink()
                    plan = p.resolve("file.rad", hardware(), assets=assets)
                    self.assertEqual(plan["route"], secondary)
                    self.assertEqual(len(plan["mounts"]), 4)
                    self.assertEqual(p.native(plan)["models"]["muse15"]["tp"], 2)
                    with self.assertRaises(ValueError):
                        p.native(p.resolve("file.rad", hardware(), assets=assets, route=primary))
                self.assertFalse(p.resolve("file.rad", hardware(), assets=assets)["mounts"])

    def test_muse_single_card(self):
        from tempfile import TemporaryDirectory
        model = "muse-int4-efficient"
        with TemporaryDirectory() as tmp, patch.object(p, "identify", return_value=(model, "sha256")):
            assets = Path(tmp)
            for key in ("grouped.so", "muse-false.jinja", "shared.so", "auto.so", "muse-auto-core"):
                (assets/key).touch()
            def get(route=None):
                return p.resolve("file.rad", hardware(), ["1"], route=route, assets=assets)
            with patch.object(p, "asset_digest", side_effect=lambda path:p.REG["muse_assets"][path.name]):
                for route in ("shared", "auto"):
                    self.assertEqual(get(route)["missing"], ["solo-"+route+".so"])
                    (assets/("solo-"+route+".so")).touch()
                    plan = get(route)
                    self.assertEqual(plan["device"]["pci"], "1")
                    self.assertEqual(plan["environment"]["ROCR_VISIBLE_DEVICES"], "0")
                    self.assertEqual(p.native(plan)["models"]["muse15"]["tp"], 1)
                    self.assertNotIn("exact-tp", plan["selected"])
                    self.assertEqual(len(plan["mounts"]), 5)
                (assets/"solo-short8.so").touch()
                fixed = get("long")
                self.assertEqual(fixed["settings"]["draft-short-from"], 1)
                self.assertEqual(fixed["observations"][-1]["cached_input_tokens"], 30720)
                long = get("auto")["observations"]
                self.assertTrue(any(x["completed"] == 32 and x["input_tokens"] == 7936 for x in long))
                self.assertTrue(any(x["input_tokens"] == 130816 for x in long))
                self.assertEqual(get()["route"], "shared")
                (assets/"muse-auto-core").unlink()
                self.assertFalse(get()["mounts"])
                with self.assertRaises(ValueError):
                    get("combined")

    def test_muse_adaptive_pair(self):
        from tempfile import TemporaryDirectory
        model = "muse-int4-efficient"
        with self.assertRaises(ValueError):
            p.resolve(model+"-fp8", hardware(), route="auto")
        with TemporaryDirectory() as tmp, patch.object(p, "identify", return_value=(model, "sha256")):
            assets = Path(tmp)
            for key in ("auto.so", "grouped.so", "muse-false.jinja"):
                (assets/key).touch()
            def plan():
                return p.resolve("file.rad", hardware(), route="auto", assets=assets)
            with patch.object(p, "asset_digest", side_effect=lambda path:p.REG["muse_assets"][path.name]):
                self.assertEqual(plan()["missing"], ["muse-auto-core"])
                (assets/"muse-auto-core").touch()
                self.assertEqual(p.resolve("file.rad", hardware(), assets=assets)["route"], "shared")
                result = plan()
                self.assertEqual(result["mounts"]["/opt/radiance/bin/radiance"], str(assets/"muse-auto-core"))
                self.assertIn("muse-auto/", result["evidence"])
                self.assertEqual(result["environment"]["RADIANCE_HOME"], "/opt/radiance/share/radiance")
            self.assertFalse(plan()["mounts"])

    def test_muse_explicit_only(self):
        from tempfile import TemporaryDirectory
        model = "muse-int4-efficient"
        with TemporaryDirectory() as tmp, patch.object(p, "identify", return_value=(model, "sha256")):
            assets = Path(tmp)
            pins = p.REG["muse_assets"]
            for key in ("short2.so", "short8.so", "grouped.so", "muse-false.jinja"):
                (assets/key).touch()
            with patch.object(p, "asset_digest", side_effect=lambda path:pins[path.name]):
                automatic = p.resolve("file.rad", hardware(), assets=assets)
                self.assertEqual(automatic["route"], "shared")
                self.assertFalse(automatic["mounts"])
                for route in ("short2", "short8"):
                    plan = p.resolve("file.rad", hardware(), assets=assets, route=route)
                    self.assertIn(str(assets/(route+".so")), plan["mounts"].values())
                    self.assertEqual(p.native(plan)["models"]["muse15"]["draft-short-from"], 3)
                (assets/"shared.so").touch()
                long_plan = p.resolve("file.rad", hardware(), assets=assets, route="long")
                self.assertEqual(p.native(long_plan)["models"]["muse15"]["draft-short-from"], 1)
                self.assertIn(str(assets/"short8.so"), long_plan["mounts"].values())
                self.assertEqual(long_plan["observations"][-1]["cached_input_tokens"], 126976)
                self.assertEqual(long_plan["observations"][-2]["cached_input_tokens"], 0)
                self.assertEqual(p.resolve("file.rad", hardware(), assets=assets)["route"], "shared")
            with self.assertRaises(ValueError):
                p.native(p.resolve("file.rad", hardware(), assets=assets, route="short8"))

    def test_registry(self):
        self.assertEqual(p.REG["schema"], 1)
        for rule in p.REG["rules"].values():
            self.assertTrue((p.ROOT/rule["evidence"]).is_file(), rule)
        for name, model in p.REG["models"].items():
            for tp, profile in model["profiles"].items():
                with self.subTest(name=name, tp=tp):
                    report = p.resolve(name, hardware(tp))
                    self.assertNotEqual(report["status"], "fallback")
                    self.assertFalse(report["launch"])
                    for key in ("receipt","reference"):
                        if key in profile:
                            self.assertTrue((p.ROOT/profile[key]).is_file())
                    if "arm" in profile:
                        run = json.loads((p.ROOT/profile["receipt"]).read_text())
                        self.assertTrue(run["restored"])
                        self.assertEqual(run["image"], report["image"])
                        arm = run["arms"][profile["arm"]]
                        self.assertEqual(p.native(report), yaml.safe_load(arm["config"]))
                        self.assertEqual(name, "muse-iq%dr" % arm["bits"])

    def test_reject(self):
        for cards in (0,3):
            self.assertEqual(p.resolve("muse-iq8r", hardware(cards))["settings"], {})
        hw = hardware()
        hw["cards"][0]["bytes"] = 16<<30
        self.assertEqual(p.resolve("muse-iq8r", hw)["status"], "fallback")
        for bad in (["unknown"], ["1","1"]):
            with self.assertRaises(ValueError):
                p.resolve("muse-iq4r", hardware(), bad)
        with self.assertRaises(ValueError):
            p.resolve("muse-iq8r", hardware(), engine="v035")
        with self.assertRaises(ValueError):
            p.native(p.resolve("qwen4-fp8", hardware()))

    def test_user_limits(self):
        m = p.resolve("muse-iq8r", hardware(), overrides={"max-model-len":128000})
        self.assertEqual(m["settings"]["max-model-len"],128000)
        self.assertEqual(m["sources"]["max-model-len"],"user")
        self.assertEqual(m["measured"],{})
        for k,v in (("tp",1),("max-num-seqs",33),("max-num-seqs",1),
                    ("max-num-batched-tokens",16),("max-model-len",-1)):
            with self.assertRaises(ValueError):
                p.resolve("muse-iq8r",hardware(), overrides={k:v})

    def test_no_implicit_transfer(self):
        profile = p.resolve("qwen4-iq5r",hardware())
        self.assertNotIn("draft-short-from",profile["settings"])
        self.assertNotIn("native-w4a16",profile["selected"])
        self.assertEqual(profile["settings"]["num-speculative-tokens"],3)
        self.assertEqual(p.resolve("muse-iq8r",hardware(),["1"])["settings"]["mm-max-patches"],0)
        with patch.dict(p.REG["models"]["qwen4-iq5r"]["profiles"][2],rules=["short-block"]):
            with self.assertRaises(ValueError):
                p.resolve("qwen4-iq5r",hardware())

    def test_no_file_name_inference(self):
        self.assertEqual(p.resolve(str(Path(__file__)),hardware())["status"],"fallback")

    def test_capacity_is_evidence_only(self):
        qwen = p.resolve("qwen4-iq5r", hardware())
        long, = [r for r in qwen["observations"] if r["input_tokens"] == 126976]
        self.assertEqual(long["peak_active"], 8)
        self.assertGreater(long["p95_ttft_s"], 300)
        muse = p.resolve("muse-iq8r", hardware())
        self.assertTrue(any(r["workload"].startswith("reuse-") for r in muse["observations"]))
        changed = p.resolve("muse-iq8r", hardware(), overrides={"max-model-len": 128000})
        self.assertEqual(changed["observations"], [])

    def test_recorded_qwen_contracts(self):
        for model in ("qwen4-mxfp4","qwen4-iq5r"):
            report = p.resolve(model, hardware())
            rec = json.loads((p.ROOT/report["evidence"]).read_text())
            svc = dict(image=rec["image"], environment=rec["flags"], command=rec["command"])
            p.verify_service(report, svc)
            for field in svc:
                with self.assertRaises(ValueError):
                    p.verify_service(report, {**svc,field:{} if field=="environment" else None})

    def test_arch_and_topology(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"mem").write_text("MemTotal: 62000000 kB\nMemAvailable: 41000000 kB\n")
            for i, arch in enumerate((120001,100306)):
                node = root/f"class/kfd/kfd/topology/nodes/{i}"
                node.mkdir(parents=True)
                (node/"properties").write_text(f"gfx_target_version {arch}\nlocation_id {(3+i)*256}\ndomain 0\n")
                gpu = root/f"0000:0{3+i}:00.0"
                gpu.mkdir()
                for key, val in dict(vendor="0x1002",device="0x7551",mem_info_vram_total=32<<30).items():
                    (gpu/key).write_text(str(val))
                dr = root/f"class/drm/renderD{128+i}"
                dr.mkdir(parents=True)
                (dr/"device").symlink_to(gpu)
            self.assertEqual([c["pci"] for c in p.inventory(root, root/"mem")["cards"]], ["0000:03:00.0"])

    def test_tuner(self):
        from tune_profile import BASE, rank
        run = json.loads((BASE/"combined.json").read_text())
        def select():
            return rank(run, "muse-iq8r", ["solo","reuse-128000-16-1024"], 2)
        self.assertEqual(select()["recommendation"]["arm"], 1)
        run["arms"][1]["records"].append(dict(name="test", passed=False))
        self.assertIsNone(select()["recommendation"])
        run["restored"] = False
        with self.assertRaises(ValueError):
            select()

    def test_exclude_lossy_and_failed_calls(self):
        from tune_profile import BASE, rank
        run = json.loads((BASE/"scale.json").read_text())
        result = rank(run, "muse-iq4r", ["c8", "c16", "c32"], 2)
        self.assertEqual(result["recommendation"]["arm"], 5)
        self.assertIn("exact transport", result["rejected"][7])
        failed = json.loads((BASE/"tp1-control.json").read_text())
        with self.assertRaisesRegex(ValueError, "failed functional check"):
            rank(failed, "muse-iq8r", ["agent", "c4"], 1)

    def test_supervised_campaign(self):
        from tune_profile import BASE, campaign
        run = json.loads((BASE/"combined.json").read_text())
        for arm in run["arms"]:
            arm["tasks"] = ["solo","c32-512","contracts-low"]
            arm["records"] = [x for x in arm["records"] if x["name"] in ("solo", "c32-512", "contract")]
            if not any(x["name"] == "contract" for x in arm["records"]):
                arm["records"].extend(x for x in run["arms"][1]["records"] if x["name"] == "contract")
        with patch("performance.inventory", return_value=hardware()), patch("subprocess.run") as runner:
            runner.return_value.stdout = json.dumps(run)
            self.assertEqual(campaign("muse-iq8r",2,100,Path("mock")),run)
            run["arms"][0]["config"] = "wrong"
            runner.return_value.stdout = json.dumps(run)
            with self.assertRaises(ValueError):
                campaign("muse-iq8r",2,100,Path("mock"))


class Standalone214(unittest.TestCase):
    def test_kit_selection(self):
        for tp in (1, 2):
            hw = hardware(tp)
            cfg = p.resolve("muse-int4-efficient", hw, engine="standalone214")
            self.assertEqual(cfg["abi"], 54)
            self.assertEqual(cfg["settings"]["tp"], tp)
            self.assertEqual(cfg["settings"]["draft-depth"], "fixed")
            self.assertIn("unique physical GPU IDs", cfg["missing"])
            self.assertNotIn("mounts", cfg)
            with self.assertRaises(ValueError):
                p.native(cfg)
            for i, card in enumerate(hw["cards"]):
                card.update(unique_id=f"{i+1:016x}")
            cfg = p.resolve("muse-int4-efficient", hw, engine="standalone214")
            self.assertEqual(len(cfg["environment"]["ROCR_VISIBLE_DEVICES"].split(",")), tp)
            self.assertFalse(cfg["launch"])
            self.assertIn("original model file", cfg["missing"])
            with self.assertRaises(ValueError):
                p.resolve("muse-int4-efficient-fp8", hw, engine="standalone214")
            with self.assertRaises(ValueError):
                p.resolve("muse-int4-efficient", hw, engine="standalone214", route="original")
            with self.assertRaises(ValueError):
                p.resolve("muse-int4-efficient", hw, engine="standalone214",
                          overrides={"max-num-seqs": 5})
            self.assertEqual(p.resolve("muse-int4-efficient", hw)["engine"], "standalone")

    def test_kit_reject_wrong_binary(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as d:
            (Path(d)/"live").mkdir()
            (Path(d)/"live/auto.so").write_bytes(b"other build")
            with self.assertRaisesRegex(ValueError, "asset mismatch"):
                p.resolve("muse-int4-efficient", hardware(), assets=Path(d), engine="standalone214")


class VisionProfiles(unittest.TestCase):
    def test_refreshed_text_is_explicit(self):
        from muse_vision import HOLD, REFRESH
        for tp in (1, 2):
            for name, sha in REFRESH.items():
                cfg = p.resolve(name, hardware(tp), overrides={"mm-max-patches": 0})
                self.assertEqual(cfg["revision"], "sha256:" + sha)
                self.assertEqual(cfg["settings"]["mm-max-patches"], 0)
                self.assertEqual(cfg["settings"]["max-num-seqs"], 32)
                self.assertNotIn("vision-tower-placement", cfg["settings"])
                self.assertNotIn(HOLD, cfg["environment"])
                self.assertEqual([x["active"] for x in cfg["observations"]], [1,4,8,16,32])
                self.assertNotIn("mounts", cfg)
        for overrides in ({"mm-max-patches": 1}, {"mm-max-patches": 0, "vision-tower-placement": "disk"}):
            with self.assertRaises(ValueError):
                p.resolve("muse-int4-iq4r-v4", hardware(), overrides=overrides)
        with self.assertRaises(ValueError):
            p.resolve("muse-int4-efficient-vision", hardware(), overrides={"mm-max-patches": 0})
        with self.assertRaises(ValueError):
            p.resolve("muse-int4-iq4r-v4", hardware(), engine="standalone")

    def test_numerical_selection_is_scoped(self):
        for tp in (1, 2):
            cfg = p.resolve("muse-int4-iq4r-v4", hardware(tp))
            self.assertIn("wide-prefill", cfg["selected"])
            self.assertIn("fixed-topology-numerics", cfg["selected"])
            self.assertIn("anchored-gqa16", cfg["selected"])
            self.assertEqual("iqr128-tp2-junction" in cfg["selected"], tp == 2)
            self.assertEqual("row-relative-gqa16-window" in cfg["selected"], tp == 2)
            self.assertTrue(cfg["evidence"].endswith("/concurrency.json"))
            for other in ("muse-int4-iq3r-v4", "muse-int4-efficient-vision"):
                plan = p.resolve(other, hardware(tp))
                self.assertNotIn("wide-prefill", plan["selected"])
                self.assertNotIn("anchored-gqa16", plan["selected"])
                self.assertNotIn("row-relative-gqa16-window", plan["selected"])

    def test_g32_profile(self):
        from tempfile import TemporaryDirectory
        model = "muse-int4-iq4r-v4"
        hw = dict(hardware(), MemAvailable=39<<30)
        plan = p.resolve(model, hw, route="g32")
        self.assertEqual(plan["settings"]["kv-cache-dtype"], "i8")
        self.assertEqual(plan["settings"]["kv-streaming"], "off")
        self.assertEqual(plan["environment"]["RAD_MUSE_GLOBAL_KV"], "g32")
        self.assertEqual(p.resolve(model, hw)["environment"]["RAD_MUSE_GLOBAL_KV"], "g32")
        with self.assertRaises(ValueError):
            p.native(plan)  # preview has no verified model or plugins
        for name, host in ((model, hardware(1)), ("muse-int4-efficient-vision", hw),
                           (model, dict(hw, MemAvailable=31<<30))):
            with self.assertRaises(ValueError):
                p.resolve(name, host, route="g32")
        with TemporaryDirectory() as tmp:
            core = Path(tmp)/"hip/bin/radiance"
            core.parent.mkdir(parents=True)
            core.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "asset mismatch"):
                p.resolve(model, hw, assets=tmp, route="g32")

    def test_g32_variants_and_controls(self):
        hw = dict(hardware(), MemAvailable=39<<30)
        for name in [*p.REFRESH, "muse-int4-efficient-trial535-vision"]:
            with self.subTest(name=name):
                for opt in (None, "auto", "g32", "int8", "bf16"):
                    plan = p.resolve(name, hw, route=opt)
                    self.assertEqual(plan["route"], opt if opt in ("int8", "bf16") else "g32")
                    self.assertEqual(plan["settings"]["kv-cache-dtype"], "bf16" if opt == "bf16" else "i8")
                    self.assertEqual("RAD_MUSE_GLOBAL_KV" in plan["environment"], opt not in ("bf16", "int8"))
                    self.assertEqual(plan["settings"]["vision-tower-placement"], "disk")
                    self.assertEqual(plan["observations"], [])
                    with self.assertRaises(ValueError):
                        p.native(plan)
                with self.assertRaises(ValueError):
                    p.resolve(name, hardware(1), route="g32")

    def test_g32_complete_bundle(self):
        from tempfile import TemporaryDirectory
        import efficient214
        model = "muse-int4-iq4r-v4"
        hw = dict(hardware(), MemAvailable=39<<30)
        for i, card in enumerate(hw["cards"], 1):
            card["unique_id"] = f"{i:016x}"
        kit = Path(__file__).resolve().parents[1]/"upstream/standalone-214"
        pins = json.loads((kit/"profile.json").read_text())["files"]
        pins.update(json.loads((kit/"returning.json").read_text())["base"])
        pins.update(json.loads((kit/"g32/assets.json").read_text())["files"])
        with TemporaryDirectory() as tmp, patch.object(p, "identify", return_value=(model, "sha256")):
            for rel in pins:
                asset = Path(tmp)/rel
                asset.parent.mkdir(parents=True, exist_ok=True)
                asset.touch()
            with patch.object(efficient214, "_asset_sha", lambda path: pins[path.relative_to(tmp).as_posix()]):
                auto = p.resolve(model, hw, assets=tmp)
                self.assertFalse(auto["missing"])
                self.assertEqual(auto["route"], "g32")
                self.assertEqual(auto["environment"]["RAD_MUSE_GLOBAL_KV"], "g32")
                for name in json.loads((kit/"g32/variants.json").read_text()):
                    with self.subTest(name=name), patch.object(p, "identify", return_value=(name, "sha256")):
                        selected = p.resolve(name, hw, assets=tmp)
                        self.assertFalse(selected["missing"])
                        self.assertEqual(selected["route"], "g32")
                        for control in ("int8", "bf16"):
                            user = p.resolve(name, hw, assets=tmp, route=control)
                            self.assertNotIn("RAD_MUSE_GLOBAL_KV", user["environment"])
                            self.assertEqual(user["settings"]["kv-cache-dtype"], "i8" if control=="int8" else "bf16")
                fallback = p.resolve(model, hw, route="returning", assets=tmp)
                self.assertNotIn("RAD_MUSE_GLOBAL_KV", fallback["environment"])
                pins["live/auto.so"] = "stale"
                with self.assertRaisesRegex(ValueError, "asset mismatch"):
                    p.resolve(model, hw, assets=tmp)

    def test_returning_agents(self):
        model = "muse-int4-iq4r-v4"
        hw = dict(hardware(), MemAvailable=39<<30)
        for override in (None, {"mm-max-patches": 0}):
            cfg = p.resolve(model, hw, route="returning", overrides=override)
            settings = cfg["settings"]
            self.assertEqual(settings["max-num-batched-tokens"], 1024)
            self.assertEqual(settings["prefix-resume"], "exact")
            self.assertEqual(settings["prefix-cache-mib"], 12288)
            self.assertEqual(settings["checkpoint-slots"], 40)
            self.assertEqual(settings["max-num-seqs"], 32)
            self.assertEqual(settings["mm-max-patches"], 0 if override else 4096)
            self.assertFalse(cfg["launch"])
            self.assertEqual(cfg["observations"], [])
            with self.assertRaises(ValueError):
                p.native(cfg)
        for name, host in ((model, hardware(1)), (model, hardware()),
                           (model, dict(hw, MemAvailable=25<<30)),
                           ("muse-int4-iq3r-v4", hw), ("muse-int4-efficient", hw)):
            with self.assertRaises(ValueError):
                p.resolve(name, host, route="returning")
        with self.assertRaises(ValueError):
            p.resolve(model, hw, route="returning", overrides={"vision-tower-placement":"vram"})
        for route in (None, "auto"):
            for overrides in (None, {"mm-max-patches": 0}, {"vision-tower-placement": "disk"}):
                plan = p.resolve(model, hw, route=route, overrides=overrides)
                self.assertEqual(plan, p.resolve(model, hw, route="g32", overrides=overrides))
                self.assertEqual(plan["settings"]["kv-streaming"], "off")
        self.assertEqual(p.resolve(model, dict(hw, MemAvailable=32<<30))["route"], "g32")
        for plan in (p.resolve(model, hw, route="cold"),
                     p.resolve(model, dict(hw, MemAvailable=(32<<30)-1)),
                     p.resolve(model, hw, overrides={"vision-tower-placement":"ram"})):
            self.assertEqual(plan["settings"]["max-num-batched-tokens"], 4096)
            self.assertTrue(plan["evidence"].endswith("concurrency.json"))
        with self.assertRaises(ValueError):
            p.resolve(model, hardware(1), route="cold")

    def test_vision_and_fleet(self):
        from muse_vision import HOLD, VISION, render
        for tp in (1, 2):
            with patch.dict("os.environ", {}, clear=True):
                for name in VISION:
                    plan = p.resolve(name, hardware(tp))
                    s = plan["settings"]
                    self.assertEqual(plan["engine"], "standalone214")
                    self.assertEqual(s["vision-tower-placement"], "disk")
                    self.assertEqual(s["mm-max-patches"], 4096)
                    self.assertEqual(plan["environment"][HOLD], "300000")
                    self.assertFalse(plan["observations"])
                    self.assertFalse(plan["launch"])
                    self.assertNotIn("mounts", plan)
                    for placement in ("ram", "vram"):
                        result = p.resolve(name, hardware(tp), overrides={"vision-tower-placement": placement})
                        self.assertEqual(result["settings"]["vision-tower-placement"], placement)
                        self.assertNotIn(HOLD, result["environment"])
                base = p.resolve("muse-int4-efficient", hardware(tp), engine="standalone214")
                self.assertNotIn(HOLD, base["environment"])
                self.assertNotIn("vision-tower-placement", base["settings"])
                self.assertEqual(base["settings"]["mm-max-patches"], 0)
            with patch.dict("os.environ", {HOLD: "30000"}):
                fleet, env = render(tp, True, "disk")
                self.assertEqual(env[HOLD], "30000")
                for m in fleet["models"].values():
                    self.assertEqual(m["vision-tower-placement"], "disk")
                    self.assertEqual(m["tp"], tp)
            with patch.dict("os.environ", {HOLD: "-1"}):
                with self.assertRaises(ValueError):
                    render(tp, False, "disk")
        with self.assertRaises(ValueError):
            p.resolve(name, hardware(), overrides={"vision-tower-placement": "ssd"})
