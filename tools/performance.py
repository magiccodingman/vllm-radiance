"""Resolve a profile without opening a GPU, starting a server or changing defaults."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import yaml

from muse_vision import REFRESH, VISION

ROOT = Path(__file__).resolve().parents[1]
REG = yaml.safe_load((ROOT / "performance/registry.yaml").read_text())


def read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return None


def inventory(root=Path("/sys"), mem=Path("/proc/meminfo")):
    nodes = {}
    for p in (root / "class/kfd/kfd/topology/nodes").glob("*/properties"):
        values = dict(line.split() for line in p.read_text().splitlines() if len(line.split()) == 2)
        if values.get("gfx_target_version") == "120001":
            nodes[int(values["domain"]), int(values["location_id"])] = "gfx1201"
    cards = []
    for node in sorted((root / "class/drm").glob("renderD*")):
        d = (node / "device").resolve()
        if not re.fullmatch(r"[\da-f]{4}:[\da-f]{2}:[\da-f]{2}\.\d", d.name):
            continue
        domain, bus, dev, fn = [int(x, 16) for x in re.split("[:.]", d.name)]
        arch = nodes.get((domain, bus*256+dev*8+fn))
        if not arch:
            continue
        h = REG["hardware"][arch]
        if any(read(d / key) != h[key] for key in ("vendor", "device")):
            continue
        size = int(read(d / "mem_info_vram_total") or 0)
        used = read(d / "mem_info_vram_used")
        cards.append(dict(pci=d.name, render=node.name, unique_id=read(d/"unique_id"), arch=arch, bytes=size,
                          free_bytes=size-int(used) if used else None,
                          link=read(d/"current_link_speed"), lanes=read(d/"current_link_width"),
                          upstream=d.parent.name))
    ram = {s.split(":")[0]: int(s.split()[1])*1024 for s in mem.read_text().splitlines()
           if s.startswith(("MemTotal:", "MemAvailable:"))}
    return dict(cards=cards, **ram)


def asset_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bind_efficient(report, profile, model, route, assets):
    """Prefer the measured shared head for each file, without crossing draft formats."""
    automatic = profile["routes"]
    explicit = profile.get("explicit_routes", {})
    routes = {**automatic, **{k:v["lane"] for k,v in explicit.items()}}
    if route and route not in routes:
        raise ValueError("incompatible Muse draft and architecture")
    pins = REG["muse_assets"]
    verified = {}
    variant = explicit.get(route, {})
    executable = variant.get("executable", profile.get("executable"))
    # Route names describe behavior. TP1 owns the entire vocabulary and
    # needs its own binary even when the route has the same name as TP2.
    plugins = {r:profile.get("plugins", {}).get(r, r)+".so" for r in automatic}
    plugins.update({r:v["plugin"]+".so" for r,v in explicit.items()})
    if assets:
        names = [plugins[route]] if route else [plugins[r] for r in automatic]
        if executable:
            names.append(executable)
        for filename in ["grouped.so", "muse-false.jinja", *names]:
            path = assets / filename
            if path.is_file() and asset_digest(path) == pins[filename]:
                verified[filename] = str(path.resolve())
    chosen = route or next((r for r in automatic if plugins[r] in verified), next(iter(automatic)))
    run, lane = routes[chosen]
    report["evidence"] = variant.get("receipt", profile["receipt"])
    rows = json.loads((ROOT/report["evidence"]).read_text())
    matches = [x for x in rows if x["run"] == run and x["lane"] == lane]
    if len(matches) != 1:
        raise ValueError("missing or duplicate Muse lane")
    arm = matches[0]
    arch = plugins[chosen]
    cfg = yaml.safe_load(arm["config"])
    settings = cfg["models"]["muse15"]
    if (arm["session_exit"] != 0 or not arm["restored"] or not arm["lane_finished"]
            or arm["image"] != report["image"].split("@")[-1]
            or sorted(arm["plugins"]) != sorted([pins["grouped.so"], pins[arch]])
            or arm["source"] != ("fp8.rad" if "combined" in routes else "mix-efficient-df.rad")
            or settings["tp"] != report["tp"] or settings["tp-wire"] != "exact"
            or settings.get("profile-ops")):
        raise ValueError("unmatched Efficient evidence")
    if chosen in explicit:
        spec = explicit[chosen]
        marker = f"short block of {spec['rows']} row(s)"
        if (settings["draft-short-from"] != spec["threshold"] or
                not any(marker in line for line in arm["dispatch"])):
            raise ValueError("unverified short-block geometry")
    targets = {arch: "/opt/radiance/share/radiance/architectures/museglimmer.so",
               "grouped.so": "/opt/radiance/share/radiance/kernels/museqad.so",
               "muse-false.jinja": settings["override-chat-template"]}
    if executable:
        observed = {int(s.split(" rows=")[1].split()[0]) for s in arm["policy"] if " rows=" in s}
        if (arm["engine_sha256"] != pins[executable] or arm["feedback"]
                or settings["num-speculative-tokens"] != 15
                or observed != ({2, 4, 8, 16} if chosen == "auto" else set())):
            raise ValueError("unverified Muse engine or schedule")
        targets[executable] = "/opt/radiance/bin/radiance"
        report["environment"] = {"RADIANCE_HOME": "/opt/radiance/share/radiance"}
    if report["tp"] == 1:
        # The launcher must expose just this render node alongside /dev/kfd.
        if (arm["visible"] != "0" or not any("loaded on card(s) 0 in " in line for line in arm["placement"])
                or not any(x["size"] == x["peak"] == len(x["rows"]) == 32 for x in arm["rows"])):
            raise ValueError("unverified single-card placement or concurrency")
        card = report["hardware"]["cards"][0]
        report["device"] = {"pci":card["pci"], "render":card.get("render")}
        report.setdefault("environment", {})["ROCR_VISIBLE_DEVICES"] = "0"
    missing = [k for k in targets if k not in verified]
    if report["identity"] != "sha256":
        missing.append("verified RAD2 model path")
    report.update(route=chosen, alternatives=list(routes), missing=missing,
                  receipt_lane=[run.rsplit("-", 1)[-1],lane], memory=cfg["memory"], mounts={},
                  required={k:pins[k] for k in targets})
    if not missing:
        report["mounts"] = {v:verified[k] for k,v in targets.items()}
        report["mounts"][settings["model"]] = str(Path(model).resolve())
    def observation(wave):
        if len(wave["rows"]) != wave["size"] or any(x["tokens"] != wave["count"] for x in wave["rows"]):
            raise ValueError("incomplete Muse wave")
        return dict(input_tokens=wave["context"], output_tokens=wave["count"], submitted=wave["size"],
                    completed=len(wave["rows"]), peak_active=wave["peak"],
                    aggregate_output_tps=wave["tps"], p95_ttft_s=wave["ttft95"])

    report["observations"] = [observation(w) for w in arm["rows"] if w["count"] > 32]
    if "context_lane" in variant:
        extra = [x for x in rows if [x["run"], x["lane"]] == variant["context_lane"]]
        same = ("source", "image", "plugins", "engine_sha256", "config", "feedback", "visible")
        if (len(extra) != 1 or any(extra[0][k] != arm[k] for k in same)
                or extra[0]["session_exit"] or not extra[0]["restored"] or not extra[0]["lane_finished"]):
            raise ValueError("unmatched context profile")
        report["context_lane"] = variant["context_lane"]
        cache = iter(extra[0]["cache"])
        for wave in extra[0]["rows"]:
            if wave["context"] <= 2048:
                continue
            obs = observation(wave)
            hits = []
            for _ in wave["rows"]:
                length, hit = next(cache, (-1, -1))
                if length != wave["context"] or not 0 <= hit <= length:
                    raise ValueError("unmatched context cache receipt")
                hits.append(hit)
            if min(hits) == max(hits):
                obs["cached_input_tokens"] = hits[0]
            if wave["size"] == 1:
                obs["decode_tps"] = wave["rows"][0]["decode_tps"]
            report["observations"].append(obs)
        if next(cache, None) is not None:
            raise ValueError("unexpected context cache receipt")
    if chosen == "long":
        # Only this solo panel has a one-to-one ordered cache log.
        observations = [x for x in report["observations"] if x["input_tokens"] > 2048]
        long_rows = [x for x in arm["rows"] if x["context"] > 2048]
        for obs, row, (length, hit) in zip(observations, long_rows, arm["cache"], strict=True):
            if row["size"] != 1 or length != row["context"] or not 0 <= hit <= length:
                raise ValueError("long-context cache evidence mismatch")
            obs.update(cached_input_tokens=hit, decode_tps=row["rows"][0]["decode_tps"])
        report["observations"] = observations
    return settings


def identify(model):
    if model in VISION:
        return model, "named"
    if model in REG["models"]:
        return model, "named"
    p = Path(model)
    directory = p.is_dir()
    if directory:
        p /= "config.json"
    with p.open("rb") as f:
        sha = hashlib.sha256()
        for chunk in iter(lambda: f.read(4 << 20), b""):
            sha.update(chunk)
        digest = sha.hexdigest()
    if not directory:
        for name, sha in VISION.items():
            if sha == digest:
                return name, "sha256"
    field = "config_sha256" if directory else "sha256"
    for name, record in REG["models"].items():
        if record.get(field) == digest:
            return name, field
    return None, "unknown"


def resolve(model, hw, devices=None, overrides=None, engine=None, route=None, assets=None):
    cards = hw["cards"]
    if devices:
        if len(set(devices)) != len(devices):
            raise ValueError("duplicate PCI address")
        by_id = {c["pci"]:c for c in cards}
        if set(devices) - by_id.keys():
            raise ValueError("requested GPU unavailable or unsupported")
        cards = [by_id[x] for x in devices]
    name, identity = identify(model)
    tp = len(cards)
    if route in ("g32", "int8", "bf16") and (tp != 2 or
            (name not in REFRESH and name != "muse-int4-efficient-trial535-vision")):
        raise ValueError("KV precision selection requires a verified Muse TP2 model")
    if route in ("returning", "cold") and (name != "muse-int4-iq4r-v4" or tp != 2):
        raise ValueError(f"{route} requires the refreshed IQ4R V4 and two GPUs")
    rec = REG["models"].get(name, {})
    if name in VISION:
        if engine not in (None, "standalone214"):
            raise ValueError("Efficient vision requires standalone214")
        engine = "standalone214"
        rec = dict(REG["models"]["muse-int4-efficient"], revision="sha256:" + VISION[name])
    profile = rec.get("profiles", {}).get(tp, {})
    if (route or assets) and "routes" not in profile:
        raise ValueError("Muse options require a matching Efficient profile")
    h = REG["hardware"]["gfx1201"]
    report = dict(schema=1, model=name, identity=identity, revision=rec.get("revision"),
                  hardware={**hw, "cards":cards}, tp=tp, status="fallback", settings={},
                  rejected={}, selected=[], launch=False)
    if (not profile or hw.get("MemTotal", 0) < h["min_ram_gib"]*2**30 or
            any(c["arch"]!="gfx1201" or c["bytes"] < h["min_vram_gib"]*2**30 for c in cards)):
        report["reason"] = "no matching model, TP or memory envelope; retain runtime defaults"
        if overrides:
            raise ValueError("no profile for overrides")
        return report
    if engine == "standalone214":
        import efficient214
        return efficient214.resolve(ROOT, report, model, assets, route, overrides,
                                    REG["engines"]["standalone"])
    family = REG["families"][rec["family"]]
    caps = set(family["capabilities"] + rec.get("capabilities", []))
    runtime = profile["engine"]
    if engine and engine != runtime:
        raise ValueError("runtime mismatch")
    reference = profile.get("reference")
    report.update(family=rec["family"], capabilities=sorted(caps), engine=runtime,
                  image=REG["engines"][runtime] if not reference else None,
                  status="reference" if reference else "experimental",
                  evidence=profile.get("receipt"), reference=reference,
                  adapter=profile.get("adapter"), measured=profile.get("measured", {}))
    if set(profile.get("rules", [])) - REG["rules"].keys():
        raise ValueError("unregistered rule")
    for rule, constraints in REG["rules"].items():
        if rule not in profile.get("rules", []):
            report["rejected"][rule] = "no evidence for this combination"
            continue
        if (runtime != constraints["engine"] or not set(constraints["requires"]) <= caps or
                set(constraints["conflicts"]) & (caps | set(profile["rules"]))):
            raise ValueError("incompatible rule: "+rule)
        report["selected"].append(rule)
    if reference and rec["family"] == "flash":
        data = json.loads((ROOT/profile["receipt"]).read_text())
        cfg = yaml.safe_load((ROOT/reference).read_text())
        if cfg != yaml.safe_load(data["config"]):
            raise ValueError("Flash reference drift")
        report["settings"] = cfg["models"]["flashnext"]
        report["memory"] = cfg["memory"]
        report["status"] = "experimental"
        report["image"] = data["image"]
        report["build"] = "requires mounted reference build and writable /stats"
        if overrides:
            raise ValueError("no Flash overrides")
        return report
    if reference:
        if overrides:
            raise ValueError("use the reference launcher for overrides")
        report["settings"] = profile.get("settings", {})
        return report
    layers = {"hardware":h["settings"], "architecture":family["settings"]}
    # Observed peaks inform admission planning but do not grant capacity.
    report["observations"] = []
    if "routes" in profile:
        layers["measured"] = bind_efficient(report, profile, model, route, assets)
    elif "arm" in profile:
        run = json.loads((ROOT/profile["receipt"]).read_text())
        if not run["restored"] or run["status"] != 0 or run["image"] != report["image"]:
            raise ValueError("invalid standalone receipt")
        arm = run["arms"][profile["arm"]]
        if not arm["completed"] or arm["revision"] != rec["revision"] or arm["tp"] != tp:
            raise ValueError("receipt binding failed")
        cfg = yaml.safe_load(arm["config"])
        layers["measured"] = cfg["models"]["muse15"]
        report["memory"] = cfg["memory"]
        for row in arm["records"]:
            if "tps" not in row or "peak" not in row or row["name"].startswith(("warm", "prime-")):
                continue
            peak = row["peak"]
            report["observations"].append(dict(
                workload=row["name"], submitted=row["submitted"], completed=len(row["rows"]),
                peak_active=peak.get("vllm:num_requests_running"),
                peak_queued=peak.get("vllm:num_requests_waiting"),
                aggregate_output_tps=row["tps"], p95_ttft_s=row["ttft"]["p95"]))
    else:
        receipt = json.loads((ROOT/profile["receipt"]).read_text())
        if receipt["status"] != 0 or not receipt["restored_stream"] or receipt["image"] != report["image"]:
            raise ValueError("invalid vLLM receipt")
        fields = ("input_tokens", "output_tokens", "submitted", "completed", "peak_active",
                  "peak_queued", "aggregate_output_tps", "p95_ttft_s", "expected_cached_tokens")
        report["observations"] = [{key: wave.get(key) for key in fields}
                                  for wave in receipt["capacity"]]
        layers["measured"] = profile["settings"]
    settings = report["settings"]
    origins = {}
    for source, values in layers.items():
        for key, value in values.items():
            settings[key] = value
            origins[key] = source
    for key, value in (overrides or {}).items():
        if (key not in ("max-num-seqs", "max-model-len", "max-num-batched-tokens")
                or runtime != "standalone" or type(value) is not int or not 1 <= value <= settings[key]):
            raise ValueError("unsupported override: "+key)
        settings[key] = value
        origins[key] = "user"
    if overrides:
        if settings["max-num-seqs"] < settings.get("draft-short-from", 1):
            raise ValueError("unreachable draft threshold")
        if settings["max-model-len"] < max(settings.get("default-max-tokens", 0), settings["max-num-batched-tokens"]) or settings["max-num-batched-tokens"] < settings["max-num-seqs"]*(1+settings["num-speculative-tokens"]):
            raise ValueError("invalid token budget")
        report.update(status="unmeasured", measured={}, observations=[])
    report["sources"] = origins
    report["admission"] = "separate lease and live free-memory check required"
    return report


def native(report):
    if report.get("missing"):
        raise ValueError("unverified assets: "+", ".join(report["missing"]))
    if report.get("engine") == "standalone214" and report.get("mounts"):
        return dict(server=report["server"], memory=report["memory"],
                    models={"muse15":report["settings"]})
    if report["status"] not in ("experimental", "unmeasured") or report.get("engine") != "standalone":
        raise ValueError("no standalone render for this profile")
    if report["family"] == "flash":
        return yaml.safe_load((ROOT/report["reference"]).read_text())
    return dict(server={"host":"0.0.0.0", "port":8000}, memory=report["memory"],
                models={"muse15":report["settings"]})


def compose(report, template, scratch=None, models=None):
    """Apply an overlay only to the existing Qwen4 RC1 research template."""
    if report.get("adapter") not in ("iq5r", "quark"):
        raise ValueError("profile has no RC1 adapter")
    doc = json.loads(template.read_text())
    svc = doc["services"]["qwen4"]
    ports = svc.get("ports", [])
    if (len(doc["services"]) != 1 or len(ports) != 1 or
            ports[0].get("host_ip") != "127.0.0.1" or svc.get("network_mode") == "host"):
        raise ValueError("expected isolated loopback RC1 template")
    if [x["source"].split("/")[-1] for x in svc["devices"] if "render" in x["source"]] != [
            c["render"] for c in report["hardware"]["cards"]]:
        raise ValueError("template device mismatch")
    mounts = {v["target"]:Path(v["source"]).name for v in svc["volumes"] if v.get("type")=="bind"}
    if (mounts.get("/model") != "Qwen4-35B-A3B-Quark-MXFP4-"+REG["models"]["qwen4-mxfp4"]["revision"]
            or mounts.get("/models/qwen4-dflash2") != "Qwen4-35B-A3B-Dflash2-cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"):
        raise ValueError("base model or draft path mismatch")
    args = svc["command"]
    for arg in ("/model", "--tensor-parallel-size=2", "--max-num-seqs=2",
                "--max-model-len=131072", "--kv-cache-memory-bytes=2684354560",
                "--max-num-batched-tokens=6144", "--kv-cache-dtype=fp8"):
        if args.count(arg) != 1:
            raise ValueError("unexpected base template: "+arg)
    svc.update(image=report["image"], entrypoint=["vllm","serve"])
    env = svc["environment"]
    if env.get("RADIANCE_QUARK_MXFP4_MOE") != "1" or env["NCCL_P2P_DISABLE"] != "1":
        raise ValueError("unexpected Quark or transport flags")
    env.update(RADIANCE_USE_R4D_AR_QUANT="0", RADIANCE_USE_R4D_AR="1",
               RADIANCE_DYNAMIC_WIDTH="0", RADIANCE_DRAFT_RERANK="0", RADIANCE_VERIFY_HEAD="0")
    settings = report["settings"]
    if report["adapter"] == "iq5r":
        if not scratch or not models:
            raise ValueError("provide IQ5R --scratch and --models roots")
        preview = ROOT/"upstream/iqr-preview"
        import importlib.util
        def load(path):
            spec = importlib.util.spec_from_file_location(path.stem, path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
        load(preview/"stage3_config.py").configure(svc, scratch, models, preview)
        load(ROOT/"benchmarks/results/20261220-helper-stage3/variants.py").experiment(svc, scratch, "control")
    else:
        for i, arg in enumerate(args):
            key, _, val = arg.partition("=")
            if key == "--compilation-config":
                val = json.dumps(dict(mode=0, cudagraph_mode="FULL_DECODE_ONLY",
                                      cudagraph_capture_sizes=[4,8,16,32,48,64]))
            elif key == "--speculative-config":
                spec = json.loads(val)
                del spec["quantization"]
                val = json.dumps(spec)
            elif key.lstrip("-") in settings:
                val = str(settings[key.lstrip("-")])
            else:
                continue
            args[i] = key+"="+val
        args.extend(["--attention-backend=TRITON_ATTN","--dtype=bfloat16"])
    for key, val in settings.items():
        if key == "num-speculative-tokens":
            continue
        if svc["command"].count(f"--{key}={val}") != 1:
            raise ValueError("adapter drift: "+key)
    spec, = [json.loads(x.split("=",1)[1]) for x in svc["command"] if x.startswith("--speculative-config=")]
    if spec["method"] != "dflash" or spec["num_speculative_tokens"] != 3 or "quantization" in spec:
        raise ValueError("unexpected draft")
    verify_service(report, svc)
    return doc


def verify_service(report, svc):
    historical = json.loads((ROOT/report["evidence"]).read_text())
    if (svc["image"] != historical["image"] or historical["command"] != svc["command"]
            or any(svc["environment"].get(k) != v for k,v in historical["flags"].items())):
        raise ValueError("measured Qwen4 command, runtime or flag drift")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", help="registered ID, .rad file or HF directory")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--pci", action="append", help="select a physical card, repeat for TP2")
    ap.add_argument("--engine", choices=[*REG["engines"], "standalone214"])
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--format", default="plan", choices=["plan","yaml","compose","bundle"])
    ap.add_argument("--template", type=Path)
    ap.add_argument("--scratch", type=Path)
    ap.add_argument("--models", type=Path)
    ap.add_argument("--route", choices=["shared","original","combined","native3","short8","short2","long","auto","returning","cold","g32","int8","bf16"])
    ap.add_argument("--assets", type=Path)
    ap.add_argument("--experimental", action="store_true")
    args = ap.parse_args()
    if args.list:
        print(json.dumps({**REG, "standalone214_vision": VISION}, indent=2))
        return
    if not args.model:
        ap.error("--model is required")
    try:
        overrides = {}
        for item in args.set:
            k,v = item.split("=",1)
            if k in overrides:
                raise ValueError("duplicate override")
            overrides[k] = v if k == "vision-tower-placement" else int(v)
        plan = resolve(args.model, inventory(), args.pci, overrides, args.engine, args.route, args.assets)
        if args.format == "plan":
            print(json.dumps(plan, indent=2))
            return
        if not args.experimental:
            raise ValueError("rendering requires --experimental")
        if args.format == "bundle":
            if not plan.get("mounts"):
                raise ValueError("bundle requires a verified Efficient model and plugins")
            print(json.dumps(dict(image=plan["image"], route=plan["route"],
                                  config=native(plan), launch=False,
                                  **{k:plan[k] for k in ("device", "environment") if k in plan},
                                  volumes=[f"{src}:{dst}:ro" for dst,src in plan["mounts"].items()]), indent=2))
        elif args.format == "yaml":
            if plan.get("route") == "g32":
                raise ValueError("G32 requires --format bundle for its environment")
            print(yaml.safe_dump(native(plan), sort_keys=False), end="")
        else:
            if not args.template:
                raise ValueError("compose needs an RC1 --template")
            print(json.dumps(compose(plan,args.template,args.scratch,args.models),indent=2))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
