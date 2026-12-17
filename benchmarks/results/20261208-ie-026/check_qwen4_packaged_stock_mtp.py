"""Check unmarked stock TP2 native MTP and paired greedy/sampled repeatability."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Barrier
from urllib.request import urlopen

from check_qwen4_packaged_natural import BASE, MODEL, TASKS, digest, request


COUNTERS = {
    "drafts": "vllm:spec_decode_num_drafts_total",
    "drafted": "vllm:spec_decode_num_draft_tokens_total",
    "accepted": "vllm:spec_decode_num_accepted_tokens_total",
}


def counters():
    with urlopen(BASE + "/metrics", timeout=10) as response:
        lines = response.read().decode().splitlines()
    return {
        key: sum(float(line.rsplit(None, 1)[-1]) for line in lines
                 if line.startswith((name + "{", name + " ")))
        for key, name in COUNTERS.items()
    }


def run(root, frozen, *, full_decode=False):
    natural = json.loads(frozen.read_text())["cases"]
    before = counters()
    rows = []
    for task, (prompt, _) in TASKS.items():
        for temp in (0, 0.6):
            completed = []
            for _ in range(2):
                payload = dict(model=MODEL, prompt=prompt, temperature=temp, top_p=1, seed=125,
                               max_tokens=32, ignore_eos=True, logprobs=5, return_token_ids=True)
                with request("/v1/completions", payload) as response:
                    obj = json.load(response)
                choice, = obj["choices"]
                if len(choice["token_ids"]) != 32 or choice["finish_reason"] != "length":
                    raise ValueError("MTP control returned an incomplete wire")
                completed.append(choice)
            control = natural[task]["temperature_controls"][str(temp)]["arms"]["stock"]
            first = completed[0]
            rows.append(dict(task=task, temperature=temp,
                             repeat_wire_exact=all(first[k] == completed[1][k]
                                                   for k in ("token_ids", "text", "logprobs")),
                             target_only_tokens_exact=digest(first["token_ids"]) == control["output_sha256"],
                             target_only_scores_exact=digest(first["logprobs"]) == control["score_sha256"]))
    after = counters()
    delta = {key: after[key] - before[key] for key in COUNTERS}
    if not full_decode and (not delta["drafts"] > 0 or not delta["drafted"] >= delta["accepted"] > 0):
        raise ValueError("Native MTP did not return attributable proposal and acceptance counters")
    if full_decode and any(delta.values()):
        raise ValueError("The non-speculative FULL-decode control issued drafts")
    mode = "stock TP2 FULL_DECODE_ONLY" if full_decode else "stock eager TP2 MTP3"
    result = dict(image=(root / "target/image-id.txt").read_text().strip(), mode=mode,
                  counters=delta, cases=rows)
    if not full_decode:
        result["acceptance"] = delta["accepted"] / delta["drafted"]
    filename = "stock-full-decode.json" if full_decode else "stock-mtp.json"
    with (root / filename).open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


def run_marked_bypass(root, *, certified=False, task=None, temperature=0, marker_base=1601,
                      target_only=False, probe_site=None):
    fields = ("token_ids", "text", "finish_reason", "logprobs")
    prompt, _ = TASKS[task] if task is not None else next(iter(TASKS.values()))
    cases = {}
    marked = (("marked", f"ie026-mhm-cert-{marker_base}"),
              ("repeat", f"ie026-mhm-cert-{marker_base + 1}")) if certified else (
        ("marked", f"ie026-mhm-stock-{marker_base}"),
    )
    for arm, owner in (("before", None), *marked, ("after", None)):
        payload = dict(model=MODEL, prompt=prompt, temperature=temperature, top_p=1, seed=125, max_tokens=32,
                       ignore_eos=True, logprobs=5, return_token_ids=True)
        if owner is not None:
            payload["request_id"] = owner
        before = counters()
        with request("/v1/completions", payload) as response:
            choice, = json.load(response)["choices"]
        delta = {key: value - before[key] for key, value in counters().items()}
        expected_counters = (not any(delta.values()) if target_only else
                             delta["drafts"] > 0 and delta["drafted"] >= delta["accepted"] > 0)
        if (len(choice["token_ids"]) != 32 or choice["finish_reason"] != "length"
                or not expected_counters):
            raise ValueError("Marked stock test did not supply complete speculative evidence")
        cases[arm] = {"wire_sha256": digest([choice[field] for field in fields]),
                      "field_sha256": {field: digest(choice[field]) for field in fields},
                      "counters": delta}
    receipts = [
        json.loads(line)
        for rank in (0, 1)
        for line in (root / "capture" / f"rank{rank}.jsonl").read_text().splitlines()
    ]
    expected_mode = "cert" if certified else "stock"
    receipts = [row for row in receipts if any(row["request"].startswith(f"cmpl-{owner}-0")
                                               for _, owner in marked)]
    owners = {(rank, site) for rank in (0, 1) for site in ("main_qkv", "gdn_qkvz")}
    all_owned = len(receipts) == 4 * len(marked)
    for _, owner in marked:
        rows = [row for row in receipts if row["request"].startswith(f"cmpl-{owner}-0")]
        all_owned &= (len(rows) == 4 and {(row["rank"], row["site"]) for row in rows} == owners
                      and len({row["request"] for row in rows}) == 1
                      and all(row["mode"] == (expected_mode if probe_site in (None, row["site"]) else "stock")
                              and row["graph_mode"] == "NONE"
                              and row["focal_start"] == 0 and row["focal_rows"] == row["rows"]
                              for row in rows))
    stock_repeats = cases["before"] == cases["after"]
    marked_exact_stock = cases["before"] == cases["marked"]
    marked_repeats = cases["marked"] == cases["repeat"] if certified else marked_exact_stock
    filename = "marked-certified-mtp.json" if certified else "marked-stock-mtp.json"
    if target_only:
        filename = "marked-certified-target-only.json"
    if probe_site is not None:
        filename = f"{probe_site}-{filename}"
    if task is not None:
        filename = f"{task}-temperature-{temperature}-{filename}"
    with (root / filename).open("x") as stream:
        json.dump(dict(cases=cases, stock_repeats_exact=stock_repeats,
                       marked_repeats_exact=marked_repeats,
                       marked_exact_stock=marked_exact_stock,
                       marked_fields_equal_stock={field: cases["marked"]["field_sha256"][field]
                                                  == cases["before"]["field_sha256"][field]
                                                  for field in fields},
                       marked_prefill_expected_mode=all_owned, projection_receipts=receipts), stream, indent=2)
    if not stock_repeats or not marked_repeats or not all_owned:
        raise ValueError("Marked verifier failed its stock controls or the declared projection mode")


def position_fingerprints(choice, prompt_tokens, output_tokens):
    """Retain per-position digests for the synthetic diagnostic request."""
    if not isinstance(prompt_tokens, int) or prompt_tokens < 1:
        raise ValueError("missing prompt length for positional wire evidence")
    logprobs = choice["logprobs"]
    score_fields = ("token_logprobs", "top_logprobs")
    if not isinstance(logprobs, dict) or any(
        not isinstance(logprobs.get(field), list) or len(logprobs[field]) != output_tokens
        for field in score_fields
    ):
        raise ValueError("incomplete positional logprobs")
    return [
        {"query_position": prompt_tokens - 1 + offset, "token_id": digest(token),
         **{field: digest(logprobs[field][offset]) for field in score_fields}}
        for offset, token in enumerate(choice["token_ids"])
    ]


def run_stock_peers(root, *, target_only=False, admission_dir=None, prompt_end=False, tasks=TASKS):
    """Compare solo and paired stock wires without using certified markers."""
    output_tokens = 1 if prompt_end else 32
    fields = ("token_ids", "text", "finish_reason", "logprobs")
    positional = (root / "observer/target-positional-wire").is_file()

    def complete(task, start=None, owner=None):
        prompt, _ = tasks[task]
        payload = dict(model=MODEL, prompt=prompt, temperature=0, top_p=1, seed=125,
                       max_tokens=output_tokens, ignore_eos=True, logprobs=5, return_token_ids=True)
        if owner is not None:
            payload["request_id"] = owner
        if start is not None:
            start.wait(10)
        with request("/v1/completions", payload) as response:
            body = json.load(response)
            choice, = body["choices"]
        if len(choice["token_ids"]) != output_tokens or choice["finish_reason"] != "length":
            raise ValueError("Stock peer control returned incomplete generation")
        positions = position_fingerprints(choice, body["usage"]["prompt_tokens"], output_tokens) if positional else None
        return {field: digest(choice[field]) for field in fields}, positions

    cases = {}
    position_cases = {}
    for wave in ("solo_before", "paired_first", "paired_reversed", "solo_after"):
        before = counters()
        ordered_tasks = tuple(reversed(tasks)) if wave == "paired_reversed" else tuple(tasks)
        if wave.startswith("paired_"):
            start = Barrier(len(ordered_tasks))
            owners = [None] * len(ordered_tasks)
            plan = None
            if admission_dir is not None:
                plan = admission_dir / "ie024-paired-admission.json"
                if plan.exists() or len(ordered_tasks) != 2:
                    raise ValueError("Expected a fresh paired admission plan and exactly two tasks")
                owners = [f"ie023-{i:032x}" for i in (1, 2)]
                pending = plan.with_suffix(".tmp")
                with pending.open("x") as stream:
                    json.dump(owners, stream)
                pending.replace(plan)
            try:
                with ThreadPoolExecutor(max_workers=len(ordered_tasks)) as pool:
                    futures = {task: pool.submit(complete, task, start, owner)
                               for task, owner in zip(ordered_tasks, owners, strict=True)}
                    answers = {task: future.result() for task, future in futures.items()}
            finally:
                if plan is not None:
                    plan.unlink()
        else:
            answers = {task: complete(task) for task in ordered_tasks}
        delta = {key: value - before[key] for key, value in counters().items()}
        if target_only or prompt_end:
            if any(delta.values()):
                raise ValueError("Zero-draft peer control issued speculative drafts")
        elif not delta["drafted"] >= max(delta["accepted"], delta["drafts"]) > 0 or not (
            delta["drafts"] > 0 and delta["accepted"] > 0
        ):
            raise ValueError("Stock peer control did not exercise DFlash2")
        cases[wave] = dict(fields={task: result[0] for task, result in answers.items()}, counters=delta)
        if positional:
            position_cases[wave] = {task: result[1] for task, result in answers.items()}
    stable = cases["solo_before"] == cases["solo_after"]
    comparisons = {
        wave: {task: {field: observed == cases["solo_before"]["fields"][task][field]
                      for field, observed in hashes.items()}
               for task, hashes in cases[wave]["fields"].items()}
        for wave in ("paired_first", "paired_reversed")
    }
    with (root / "stock-peer-wire.json").open("x") as stream:
        json.dump(dict(cases=cases, stable_solo=stable, comparisons=comparisons), stream,
                  indent=2, allow_nan=False)
    if positional:
        with (root / "stock-peer-positions.json").open("x") as stream:
            json.dump(position_cases, stream, indent=2, allow_nan=False)
    if not stable:
        raise ValueError("Solo wires or speculation counters changed across the bracket")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("frozen", type=Path, nargs="?")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--stock-peers", action="store_true")
    modes.add_argument("--prompt-end-peers", action="store_true")
    modes.add_argument("--stock-target-only-peers", action="store_true")
    modes.add_argument("--marked-stock-bypass", action="store_true")
    modes.add_argument("--marked-certified-prefill", action="store_true")
    modes.add_argument("--marked-certified-panel", action="store_true")
    modes.add_argument("--marked-certified-target-only", choices=tuple(TASKS))
    parser.add_argument("--projection-probe-site", choices=("main_qkv", "gdn_qkvz"))
    parser.add_argument("--full-decode", action="store_true")
    parser.add_argument("--admission-dir", type=Path)
    parser.add_argument("--holdout-peer-pair", action="store_true",
                        help="Use independent C# and event-processing prompts in a stock peer bracket")
    parser.add_argument("--holdout-tasks", nargs=2, metavar=("FIRST", "SECOND"),
                        help="Override the stock holdout pair with two existing answer holdout names")
    args = parser.parse_args()
    if args.holdout_tasks and not args.holdout_peer_pair:
        parser.error("holdout tasks require --holdout-peer-pair")
    peer_bracket = args.stock_peers or args.stock_target_only_peers or args.prompt_end_peers
    if args.holdout_peer_pair and not (peer_bracket and args.admission_dir):
        parser.error("the held-out pair requires controlled paired admission")
    if args.admission_dir and not (args.stock_peers or args.stock_target_only_peers or args.prompt_end_peers):
        parser.error("paired admission requires a stock peer bracket")
    if args.projection_probe_site and not args.marked_certified_target_only:
        parser.error("projection probe requires a marked target-only control")
    if peer_bracket:
        tasks = TASKS
        if args.holdout_peer_pair:
            from check_qwen4_packaged_answer_holdouts import TASKS as answer_tasks

            names = args.holdout_tasks or ("csharp-dictionary", "idempotent-event")
            if len(set(names)) != 2 or any(name not in answer_tasks for name in names):
                parser.error("choose two distinct answer holdouts from " + ", ".join(answer_tasks))
            tasks = {
                key: (f"Give only the exact answer.\n{answer_tasks[key][0]}\nAnswer:", answer_tasks[key][1])
                for key in names
            }
        run_stock_peers(args.root, target_only=args.stock_target_only_peers,
                        admission_dir=args.admission_dir, prompt_end=args.prompt_end_peers,
                        tasks=tasks)
    elif args.marked_certified_target_only:
        run_marked_bypass(args.root, certified=True, task=args.marked_certified_target_only,
                          target_only=True, probe_site=args.projection_probe_site)
    elif args.marked_certified_panel:
        for index, task in enumerate(TASKS):
            for offset, temperature in enumerate((0, 0.6)):
                run_marked_bypass(args.root, certified=True, task=task, temperature=temperature,
                                  marker_base=1701 + 4 * index + 2 * offset)
    elif args.marked_stock_bypass or args.marked_certified_prefill:
        run_marked_bypass(args.root, certified=args.marked_certified_prefill)
    else:
        if args.frozen is None:
            parser.error("frozen wire is required for the stock panel")
        run(args.root, args.frozen, full_decode=args.full_decode)
