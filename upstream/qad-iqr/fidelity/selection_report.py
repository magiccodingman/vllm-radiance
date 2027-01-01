"""Assemble measured promotion decisions in a completed, trusted experiment lab."""

import json
import sys
from pathlib import Path

from pricing.fallback import decide, shortlist


def read(p):
    return json.loads(p.read_bytes())


def require(value, reason):
    if not value:
        raise ValueError(reason)


def native(tag, reps):
    from behavior_report import apps
    from summarize import WAVES, summarize

    root = Path("reports")
    timings = summarize(root, tag, reps, (2,))
    modes = {}
    for mode, w in (("adaptive", 15), ("target", 0)):
        trials = timings[f"tp2-draft{w}"]["trials"]
        pair = [apps(root / f"{tag}-{v}-2-{w}-apps-1") for v in ("base", "trial")]
        a, b = [r["tasks"] for r in pair]
        require(
            a.keys() == b.keys() and all(a[k]["panel"] == b[k]["panel"] for k in a),
            "task mismatch",
        )
        modes[mode] = {
            "tasks": len(a),
            "passed": [r["passed"] for r in pair],
            "lost_tasks": [
                k for k in a if a[k]["grade"] == "pass" and b[k]["grade"] != "pass"
            ],
            "speed_ratios": {
                k: [
                    r["trial"]["waves"][k]["tps"] / r["base"]["waves"][k]["tps"]
                    for r in trials
                ]
                for k in WAVES
            },
            "timing": timings[f"tp2-draft{w}"]["summary"],
        }
    return modes


def collect(t, pin, old, models, reps=0):
    root = Path("evaluation")
    policy = shortlist(t, pin, root)

    def meta(folder, name):
        data = read(folder / (name + ".json"))
        require(data["bytes"] == (folder / (name + ".rad")).stat().st_size, "size")
        return {k: data[k] for k in ("bytes", "sha256")}

    files = {"control": meta(old, t + "-plus")}
    require(files["control"]["sha256"] == pin, "baseline")
    for k in ("gradient", "robust"):
        files[k] = meta(models, t + "-" + k)
        require(files[k]["bytes"] == files["control"]["bytes"], "budget")
    result = {"files": files, "shortlist": policy, "panels": {}}
    ev = {"control": pin, "same_budget": True, "compatible": False}
    audit = read(Path(__file__).parent / "panels/overlap.json")
    sensitivity = read(root / f"{t}-sensitivity.json")
    require(
        sensitivity["base"] == pin
        and sensitivity["calibration"] == audit["calibration"]["token_sha256"],
        "calibration mismatch",
    )
    tokens = set()
    for panel, n in (
        ("screen", 8192),
        ("confirm", 8192),
        ("fresh", 24576),
        ("heldout", 65536),
    ):
        dev = panel in ("screen", "confirm")
        if not dev and policy == "original":
            result.update(selected=pin, failures=["development"])
            return result
        path = (
            root
            / ("transfer-group-gradient-robust" if dev else "transfer-" + policy)
            / t
            / panel
        )
        rows = result["panels"][panel] = {}
        for key in files if dev else ["control", policy]:
            name = key if dev or key == "control" else "trial"
            x = read(path / f"{panel}-{name}.json")
            require(
                x["identity"] == files[key]["sha256"]
                and x["name"] == name
                and x["base"] == pin
                and x["metrics"]["n"] == n
                and x["panel"] == panel
                and x["fast"] is True,
                "panel identity",
            )
            if key == "control":
                token = x["token_sha"]
                require(
                    token not in tokens and token == audit[panel]["token_sha256"],
                    "duplicate panel",
                )
                tokens.add(token)
                rows["token_sha"] = token
                if "historical_exact" in x:
                    rows["historical_exact"] = x["historical_exact"]
            require(
                x["token_sha"] == token
                and x["metrics"]["ppl"][0]
                == rows.get("control", x["metrics"])["ppl"][0],
                "teacher mismatch",
            )
            rows[key] = x["metrics"]
        if policy == "original":
            continue
        pair = [rows["control"], rows[policy]]
        e = ev[panel] = {k: [r[k] for r in pair] for k in ("mean", "p99")}
        e["flips"] = [r["flips_margin_gt_1"] for r in pair]
        e["ppl"] = [r["ppl"][1] for r in pair]
        if not dev:
            interval = (
                read(Path("logs") / ("dist3-" + t))["document_ci"]
                if panel == "fresh"
                else read(path / "paired.json")["document_interval_pct"]
            )
            rows["interval_pct"] = interval
            e["lower_gain"] = interval[0]
    ev.update(
        candidate=files[policy]["sha256"],
        paired=True,
        independent=len(tokens) == 4
        and not any(audit["fresh"]["shared_32_token_sequences"].values()),
    )
    if reps:
        bundle = read(models / f"{t}-{policy}-DF2-Vision.json")
        base = meta(old, t + "-plus-DF2-Vision")
        trial = meta(models, f"{t}-{policy}-DF2-Vision")
        require(
            bundle["recovered_sha256"] == ev["candidate"]
            and bundle["carrier_sha256"] == base["sha256"]
            and base["bytes"] == trial["bytes"],
            "bundle",
        )
        result["bundles"] = [base, trial]
        tag = "g3" + t.lower()
        binding = read(Path("reports") / (tag + "-files.json"))
        require(binding == [base["sha256"], trial["sha256"]], "native inputs")
        result["native"] = native(tag, reps)
        ev.update(result["native"], compatible=True)
    result.update(decide(pin, ev))
    return result


if __name__ == "__main__":
    from pricing.tiers import PINS

    for t in sys.argv[1:]:
        reps = len(list(Path("reports").glob(f"g3{t.lower()}-trial-2-15-timing-*")))
        print(json.dumps({t: collect(t, PINS[t], Path("/old"), Path("/models"), reps)}))
