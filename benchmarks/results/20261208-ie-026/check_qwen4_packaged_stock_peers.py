"""Run a bounded stock Qwen4 peer-parity check against isolated eager wires."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Barrier

from assess_qwen4_full_graph_telemetry import assess as graph_telemetry
from check_qwen4_packaged_natural import MODEL, TASKS, digest, request


MODES = ("eager", "full")
TEMPERATURES = (0, 0.6)


def one(task, temp, barrier, owner=None):
    prompt, _ = TASKS[task]
    payload = dict(model=MODEL, prompt=prompt, temperature=temp, top_p=1, seed=125,
                   max_tokens=32, ignore_eos=True, logprobs=5, return_token_ids=True)
    if owner is not None:
        payload["request_id"] = owner
    barrier.wait(timeout=10)
    with request("/v1/completions", payload) as response:
        obj = json.load(response)
    row, = obj["choices"]
    if row["finish_reason"] != "length" or len(row["token_ids"]) != 32:
        raise ValueError("Peer response did not preserve the declared output extent")
    return dict(task=task, temperature=temp, ids=digest(row["token_ids"]),
                scores=digest(row["logprobs"]), text=digest(row["text"]),
                prompt_tokens=obj["usage"]["prompt_tokens"])


def run(root, mode, admission_dir=None):
    results = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for temp in TEMPERATURES:
            for _ in range(2):
                barrier = Barrier(2)
                owners = [None, None]
                if admission_dir is not None:
                    owners = [f"ie023-{2 * len(results) + i + 1:032x}" for i in range(2)]
                    plan = admission_dir / "ie024-paired-admission.json"
                    next_plan = plan.with_suffix(".tmp")
                    next_plan.write_text(json.dumps(owners) + "\n")
                    next_plan.replace(plan)
                futures = [pool.submit(one, task, temp, barrier, owner)
                           for task, owner in zip(TASKS, owners, strict=True)]
                results.append([future.result() for future in futures])
    with (root / f"{mode}-peers.json").open("x") as output:
        json.dump(results, output, indent=2)


def assess(root, frozen, *, fixed=False):
    runtime = graph_telemetry((root / "full-replay-window.log").read_text(), full_rows=(1, 2))
    if not any(row["mode"] == "FULL" and row["unpadded"] == 2 and row["iterations"] > 0 for row in runtime):
        raise ValueError("No concurrent two-row FULL replay was observed")
    eager_runtime = None
    if fixed:
        eager_runtime = graph_telemetry(
            (root / "eager-replay-window.log").read_text(), required_modes=("NONE",))
        expected = {"full": {("NONE", 107, 107, 0): 4, ("FULL", 2, 2, 0): 124},
                    "eager": {("NONE", 107, 107, 0): 4, ("NONE", 2, 2, 0): 124}}
        observed = {mode: {(row["mode"], row["unpadded"], row["padded"], row["padding"]):
                           row["iterations"] for row in metrics}
                    for mode, metrics in (("full", runtime), ("eager", eager_runtime))}
        if observed != expected:
            raise ValueError("The measured eager and FULL peer schedules were not identical")
    rows = {m: json.loads((root / f"{m}-peers.json").read_text()) for m in MODES}
    archived = json.loads(frozen.read_text())["cases"]
    results = []
    for index, temp in enumerate(TEMPERATURES):
        for col, task in enumerate(TASKS):
            control = archived[task]["temperature_controls"][str(temp)]["arms"]["stock"]
            mode0, mode1 = [[rows[mode][2 * index + rep][col] for rep in (0, 1)] for mode in MODES]
            if any(row["task"] != task or row["temperature"] != temp for row in mode0 + mode1):
                raise ValueError("Peer case evidence changed task or temperature")
            if len({row["prompt_tokens"] for row in mode0 + mode1}) != 1:
                raise ValueError("Matched peer prompt geometry changed")
            results.append(dict(task=task, temperature=temp,
                                eager_peer_repeat=mode0[0] == mode0[1],
                                full_peer_repeat=mode1[0] == mode1[1],
                                eager_vs_full_exact=mode0[0] == mode1[0],
                                eager_peer_vs_isolated_ids=mode0[0]["ids"] == control["output_sha256"],
                                eager_peer_vs_isolated_scores=mode0[0]["scores"] == control["score_sha256"],
                                full_peer_vs_isolated_ids=mode1[0]["ids"] == control["output_sha256"],
                                full_peer_vs_isolated_scores=mode1[0]["scores"] == control["score_sha256"]))
    return dict(run=root.name, image=(root / "target/image-id.txt").read_text().strip(),
                runtime=runtime, eager_runtime=eager_runtime, fixed_schedule=fixed, cases=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=(*MODES, "assess"))
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--admission-dir", type=Path)
    args = parser.parse_args()
    if args.mode == "assess":
        print(json.dumps(assess(args.root, args.frozen, fixed=args.fixed), indent=2))
    else:
        run(args.root, args.mode, args.admission_dir)
