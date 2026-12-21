"""Rank comparable Muse arms. No service lifecycle or implicit GPU use."""
import argparse
import json
import math
import statistics
import subprocess
from pathlib import Path

import yaml

from performance import REG, ROOT

BASE = ROOT / "benchmarks/results/20261220-helper-muse"


def rank(receipt, name, tasks, tp, p95=None):
    rec = REG["models"][name]
    if (rec["family"] != "muse" or not receipt["restored"] or receipt["status"] != 0
            or receipt["image"] != REG["engines"]["standalone"]):
        raise ValueError("requires successful, restored, pinned Muse receipt")
    scored, rejected = [], {}
    for i, arm in enumerate(receipt["arms"]):
        rows = arm.get("records", [])
        if arm["tp"] != tp or arm["revision"] != rec["revision"] or not arm["completed"]:
            rejected[i] = "different model, topology or incomplete arm"
            continue
        config = yaml.safe_load(arm["config"])["models"]["muse15"]
        if config.get("tp-wire") != "exact" or config["tp"] != tp:
            rejected[i] = "requires matching topology and exact transport"
            continue
        if any(x.get("passed") is False or "error" in x for x in rows):
            rejected[i] = "failed functional check"
            continue
        rates = {}
        for task in tasks:
            waves = [x for x in rows if x["name"] == task and "tps" in x]
            if not waves or any(
                w["delta"].get("vllm:num_preemptions_total") != 0 or
                w["submitted"] <= 0 or len(w["rows"]) != w["submitted"] or
                not all(r["finish"] in ("stop", "length") for r in w["rows"]) or
                not math.isfinite(w["tps"]) or w["tps"] <= 0 or
                (p95 is not None and not 0 <= w["ttft"]["p95"] <= p95)
                for w in waves
            ):
                rejected[i] = "missing, invalid or outside latency limit: "+task
                break
            rates[task] = statistics.median(w["tps"] for w in waves)
        else:
            scored.append(dict(arm=i, rates=rates, options=arm["options"],
                               score=statistics.geometric_mean(rates.values())))
    if not scored:
        raise ValueError(f"no admissible arms: {rejected}")
    scored.sort(key=lambda x: x["score"], reverse=True)
    return dict(model=name, run=receipt["id"], tp=tp, ranked=scored, rejected=rejected,
                recommendation=scored[0] if len(scored)>1 else None,
                experimental=True, applied=False)


def campaign(model, tp, seconds, runner):
    """Hand a bounded experiment to a lease-aware supervisor; never own its GPUs."""
    import time
    from performance import resolve, inventory, native
    if tp != 2 or model != "muse-iq8r":
        raise ValueError("live candidate set only measured for Muse IQ8R TP2")
    if not 1 <= seconds <= 3600:
        raise ValueError("budget must be 1–3600 seconds")
    plan = resolve(model, inventory())
    if plan["tp"] != tp or plan["status"] != "experimental":
        raise ValueError("requires matching dual GPU inventory")
    source = json.loads((BASE/"combined.json").read_text())
    if native(plan) != yaml.safe_load(source["arms"][1]["config"]):
        raise ValueError("candidate drift")
    tasks = ["solo", "c32-512", "contracts-low"]
    proposal = dict(schema=1, model=model, revision=plan["revision"], image=plan["image"],
                    deadline=time.time()+seconds, tasks=tasks,
                    configs=[a["config"] for a in source["arms"]])
    # The outer supervisor owns cleanup, including after an expired budget.
    reply = subprocess.run([str(runner.resolve())], input=json.dumps(proposal),
                           stdout=subprocess.PIPE, text=True, check=True, timeout=seconds+120)
    result = json.loads(reply.stdout)
    if time.time() > proposal["deadline"]:
        raise ValueError("campaign exceeded budget")
    if len(result["arms"]) != 2:
        raise ValueError("incomplete campaign")
    for config, arm in zip(proposal["configs"],result["arms"]):
        if (arm["config"] != config or arm["tasks"] != tasks or
                arm["revision"] != plan["revision"] or arm["tp"] != tp):
            raise ValueError("wrong live candidate")
        calls = [x for x in arm["records"] if x["name"] == "contract"]
        expected = {"inspect_build", "find_symbol", "get_ticket", "read_file"}
        if (len(calls) != 4 or {x["tool"] for x in calls} != expected or
                not all(x.get("passed") is True and x["effort"] == "low" for x in calls)):
            raise ValueError("functional gate")
        for task, count in (("solo", 1), ("c32-512", 32)):
            samples = [x for x in arm["records"] if x["name"] == task]
            if not samples or any(x["submitted"] != count for x in samples):
                raise ValueError("missing or mismatched workload")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=["muse-iq8r", "muse-iq4r"])
    ap.add_argument("--receipt", type=Path)
    ap.add_argument("--runner", type=Path, help="explicit trusted lease supervisor")
    ap.add_argument("--budget", type=int, help="live supervisor budget in seconds")
    ap.add_argument("--save", type=Path, help="new recommendation file")
    ap.add_argument("--tasks", nargs="+", default=None)
    ap.add_argument("--tp", type=int, default=2, choices=[1,2])
    ap.add_argument("--max-p95", type=float)
    args = ap.parse_args()
    try:
        if args.max_p95 is not None and not 0 < args.max_p95 < math.inf:
            raise ValueError("invalid latency")
        if args.runner:
            if args.receipt or not args.budget:
                ap.error("runner needs --budget and no receipt")
            receipt = campaign(args.model, args.tp, args.budget, args.runner)
            tasks = args.tasks or ["solo", "c32-512"]
        else:
            if args.budget:
                ap.error("budget requires a runner")
            if args.model == "muse-iq4r":
                filename = "iq4-tp1-width.json" if args.tp == 1 else "scale.json"
                panel = ["solo", "c4", "c8"] if args.tp == 1 else ["c8", "c16", "c32"]
            elif args.tp == 1:
                filename = "tp1-control.json"
                panel = ["agent", "c4"]
            else:
                filename = "combined.json"
                panel = ["solo", "c32-512", "reuse-128000-16-1024"]
            receipt = json.loads((args.receipt or BASE/filename).read_text())
            tasks = args.tasks or panel
        output = json.dumps(rank(receipt, args.model, tasks, args.tp, args.max_p95), indent=2)
        if args.save:
            with args.save.open("x") as out:
                out.write(output+"\n")
        print(output)
    except (subprocess.SubprocessError, KeyError, OSError, ValueError, TypeError) as exc:
        ap.error(str(exc))
