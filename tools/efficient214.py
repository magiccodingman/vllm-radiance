"""Read-only, exact-artifact resolver for the separate ABI 54 stack."""

import hashlib
import json
from pathlib import Path

import yaml
from muse_vision import REFRESH, VISION, configure


def _asset_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve(root, report, model, assets, route, overrides, image):
    use_auto = route in (None, "auto")
    refreshed = report["model"] in REFRESH
    flagship = "muse-int4-iq4r-v4"
    family = refreshed or report["model"] == "muse-int4-efficient-trial535-vision"
    kit = root / "upstream/standalone-214"
    codec = json.loads((kit / "g32/assets.json").read_text())
    core = Path(assets) / "hip/bin/radiance" if assets else None
    dedicated = (core is not None and core.is_file()
                 and _asset_sha(core) == codec["files"]["hip/bin/radiance"])
    hybrid = family and report["tp"] == 2 and (route in ("g32", "int8", "bf16")
             or (use_auto and (dedicated or not assets) and
                 report["hardware"].get("MemAvailable", 0) >= 32 * 2**30 and
                 (not overrides or overrides in ({"vision-tower-placement": "disk"}, {"mm-max-patches": 0}))))
    if hybrid and report["model"] != flagship:
        receipt = json.loads((kit / "g32/variants.json").read_text())[report["model"]]
        if (receipt["model"] != VISION[report["model"]] or receipt["matched"] != 13
                or receipt["tokens"] != 1248 or receipt["target"] != receipt["draft"]):
            raise ValueError("unverified G32 variant")
    text = (refreshed or hybrid) and overrides == {"mm-max-patches": 0}
    vision = report["model"] in VISION
    if (not vision and report["model"] != "muse-int4-efficient") or route not in (
        None,
        "auto",
        "returning",
        "g32",
        "int8",
        "bf16",
        "cold",
    ):
        raise ValueError(
            "2.14 profile requires the original Efficient DF and its auto plugin"
        )
    if overrides and not vision:
        raise ValueError("2.14 plan has no measured overrides")
    tp = report["tp"]
    receipt = kit / "profile.json"
    basis = json.loads(receipt.read_text())
    case = basis["tp"][str(tp)]
    pins = basis["files"]
    config = case["config"]
    cfg = yaml.safe_load(config)
    settings = cfg["models"]["muse15"]
    if (
        not all(row["active"] == row["concurrency"] for row in case["observations"])
        or [row["concurrency"] for row in case["observations"]] != [1, 4, 8, 16, 32]
        or basis["abi"] != 54
        or basis["image"] != image
        or report["revision"]
        != "sha256:" + VISION.get(report["model"], basis["model_sha256"])
        or settings["tp"] != tp
        or settings["tp-wire"] != "exact"
        or settings["kv-cache-dtype"] != "i8"
        or settings["mm-max-patches"] != 0
        or settings["num-speculative-tokens"] != 15
        or settings["draft-short-from"] != 3
        or not case["restored"]
        or not case["completed"]
        or hashlib.sha256(config.encode()).hexdigest() != case["config_sha256"]
        or pins["live/auto.so"] != case["plugin"]
        or pins["hip/bin/radiance"] != case["build"]
    ):
        raise ValueError("mismatched ABI 54 receipt")
    report.update(
        engine="standalone214",
        image=image,
        abi=54,
        route="auto",
        family="muse",
        status="experimental",
        settings=settings,
        evidence=str(receipt.relative_to(root)),
        observations=case["observations"],
        memory=cfg["memory"],
        selected=["shared-head", "adaptive-depth"],
        admission="Experimental. Check PCI selection, free VRAM and lease before use.",
        missing=[],
        environment={
            "RADIANCE_HOME": "/opt/radiance/share/radiance",
            "HSA_FORCE_FINE_GRAIN_PCIE": "1",
            "HSA_ENABLE_IPC_MODE_LEGACY": "0",
        },
    )
    if report["model"] == flagship or hybrid:
        evidence = kit / "concurrency.json"
        screen = json.loads(evidence.read_text())
        run = screen["tp"][str(tp)]
        replacement = run["files"]
        if (screen["sha256"] != REFRESH[flagship]
                or run["config_sha256"] != case["config_sha256"]
                or set(replacement) != {"hip/bin/radiance", "live/grouped.so",
                                        "live/auto.so", "hip/radiance_home/kernels/libr4d.so"}
                or run["passed"] is not True or run["paired"] != 96
                or run.get("segment_pairs") != 32
                or (tp == 2 and run.get("window_pairs") != 32)
                or run["continuations"] != 151 or run["vision_ok"] is not True
                or [x["concurrency"] for x in run["observations"]] != [1, 4, 8, 16, 32]
                or any(x["active"] != x["concurrency"] for x in run["observations"])):
            raise ValueError("incomplete IQ4R concurrency receipt")
        pins = {**pins, **replacement}
        report.update(evidence=str(evidence.relative_to(root)),
                      observations=run["observations"] if text else [])
        report["selected"].extend(["fixed-topology-numerics", "wide-prefill", "anchored-gqa16"])
        if tp == 2:
            report["selected"].extend(["iqr128-tp2-junction", "row-relative-gqa16-window"])
        report["admission"] += " Use the matched concurrency build. Keep TP and context cap fixed for replay."
    elif refreshed:
        evidence = kit / "iqr-v4.json"
        screen = json.loads(evidence.read_text())[report["model"]]
        run = screen["tp"][str(tp)]
        if (screen["sha256"] != REFRESH[report["model"]]
                or run["config_sha256"] != case["config_sha256"]
                or not run["vision_ok"]
                or [x["concurrency"] for x in run["observations"]] != [1, 4, 8, 16, 32]
                or any(x["active"] != x["concurrency"] for x in run["observations"])):
            raise ValueError("incomplete IQR V4 receipt")
        report.update(evidence=str(evidence.relative_to(root)),
                      observations=run["observations"] if text else [])
        report["admission"] += " Separate numerical build and greedy parity are outside this speed profile."
    if vision and not text:
        report["environment"].update(configure(settings, overrides or {}))
        report["selected"].append("vision-" + settings["vision-tower-placement"])
        report[
            "observations"
        ] = []  # Never report the text benchmark as vision performance.
        if not refreshed:
            report["evidence"] = "upstream/standalone-214/GPU.md"
        report["admission"] += (
            " Use local NVMe for disk placement. Reserve pinned RAM for image bursts."
        )
    # Select the paired core and configuration together, never just the smaller chunks.
    if report["model"] == "muse-int4-iq4r-v4" and tp == 2:
        if route == "cold":
            report["route"] = "cold"
        elif route in (None, "auto") and (text or not overrides or overrides == {"vision-tower-placement": "disk"}):
            if report["hardware"].get("MemAvailable", 0) >= 32 * 2**30:
                route = "returning"
            else:
                report["admission"] += " Returning profile needs 32 GiB available RAM. Using the standard core."
    if hybrid and use_auto:
        route = "g32"
    if route in ("returning", "g32", "int8", "bf16"):
        if (report["model"] != flagship and not hybrid) or tp != 2:
            raise ValueError("returning requires Muse IQ4R V4 TP2")
        if report["hardware"].get("MemAvailable", 0) < 32 * 2**30:
            raise ValueError("returning requires 32 GiB available host memory before startup")
        if overrides and not text and overrides != {"vision-tower-placement": "disk"}:
            raise ValueError("returning supports text or disk vision only")
        warm = json.loads((kit / "returning.json").read_text())
        if (warm["base"] != replacement or warm["model"] != REFRESH[flagship]
                or warm["passed"] is not True
                or warm["patch"] != hashlib.sha256((kit / "returning.patch").read_bytes()).hexdigest()):
            raise ValueError("unqualified returning-agent bundle")
        pins = {**pins, "hip/bin/radiance": warm["core"]}
        settings.update({"max-num-batched-tokens": 1024, "max-num-seqs": 32,
                         "max-model-len": 262144, "prefix-cache-mib": 12288,
                         "checkpoint-slots": 40, "checkpoint-policy": "tip-only",
                         "kv-streaming": "off", "prefix-resume": "exact"})
        report.update(route=route, evidence="upstream/standalone-214/returning.json",
                      observations=[])
        report["selected"].extend(["wide-tail", "restore-interleave"])
        report["admission"] += " Use a 40 GiB or larger container and check its available memory independently."
        if dedicated or hybrid:
            if (codec["model"] != warm["model"]
                    or codec["patch"] != hashlib.sha256((kit / "muse-g32.patch").read_bytes()).hexdigest()
                    or set(codec["files"]) != {"hip/bin/radiance", "live/auto.so",
                        "hip/radiance_home/architectures/museglimmer.so",
                        "hip/radiance_home/kernels/libgeneric.so",
                        "hip/radiance_home/kernels/libr4d.so"}):
                raise ValueError("invalid G32 receipt")
            pins = {**pins, **codec["files"]}
            if report["model"] != flagship:
                report["admission"] += " Variant has a short TP2 parity screen only. No long-context fidelity claim."
            if route == "bf16":
                settings["kv-cache-dtype"] = "bf16"
                report["admission"] += " BF16 control only. Reduce concurrency if memory is limited."
            if route == "g32":
                report.update(route="g32", evidence="upstream/standalone-214/g32/assets.json")
                report["selected"].append("global-g32-local-i8")
                report["environment"]["RAD_MUSE_GLOBAL_KV"] = "g32"
                report["admission"] += " Use the bundle environment. Check global 32.50 KiB and local 158.44 KiB pages."
    if report["identity"] != "sha256":
        report["missing"].append("original model file")
    # ROCr numeric ordinals can hide the second GPU inside an isolated
    # single-render-node container. Pin the hardware identity instead.
    cards = report["hardware"]["cards"]
    report["device"] = [{"pci": c["pci"], "render": c.get("render")} for c in cards]
    ids = [c.get("unique_id") or "" for c in cards]
    if len(set(ids)) != tp or not all(
        len(x) == 16 and set(x) <= set("0123456789abcdef") and int(x, 16) for x in ids
    ):
        report["missing"].append("unique physical GPU IDs")
    else:
        report["environment"]["ROCR_VISIBLE_DEVICES"] = ",".join(
            "GPU-" + x for x in ids
        )
    verified = {}
    home = "/opt/radiance/share/radiance"
    dests = {
        "hip/bin/radiance": "/opt/radiance/bin/radiance",
        "live/auto.so": home + "/architectures/museglimmer.so",
        "live/grouped.so": home + "/kernels/museqad.so",
        "muse-false.jinja": "/recipes/muse-false.jinja",
        "libomp.so": "/usr/lib/x86_64-linux-gnu/libomp.so",
    }
    for key in ["kernels.rkb", "kernels_moe.rkb"] + [
        "kernels/" + n + ".so"
        for n in ("libavx", "libgeneric", "libref", "libr4d", "spechub")
    ]:
        dests["hip/radiance_home/" + key] = home + "/" + key
    for arch in ("llama_fp8", "museglimmer"):
        dests["hip/radiance_home/architectures/" + arch + ".so"] = None
    for name, dest in dests.items():
        path = Path(assets) / name if assets else None
        if path is None or not path.is_file():
            report["missing"].append(name)
        elif _asset_sha(path) != pins[name]:
            raise ValueError("2.14 asset mismatch: " + name)
        elif not name.startswith("hip/radiance_home/"):
            verified[dest] = str(path.resolve())
    if not report["missing"]:
        # Shadow the image's entire older ABI tree before overlaying private plugins.
        tree = Path(assets) / "hip/radiance_home"
        for path in tree.rglob("*"):
            name = path.relative_to(assets).as_posix()
            if path.is_symlink() or (
                ".so" in path.name
                and name not in dests
                and not (
                    name == "hip/radiance_home/kernels/museqad.so"
                    and path.is_file()
                    and path.stat().st_size == 0
                )
            ):
                raise ValueError("unexpected ABI 54 asset: " + name)
        report["mounts"] = {
            home: str(tree.resolve()),
            **verified,
            "/models/muse.rad": str(Path(model).resolve()),
        }
    report["server"] = cfg["server"]
    return report
