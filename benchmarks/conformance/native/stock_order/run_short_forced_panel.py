"""Replay saved short mixed histories with the maintained native worker."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from secrets import token_hex
from threading import Barrier

from check_qwen4_host_kv_retention import post
from check_qwen4_mtp_parity import load
from qwen_r9700_lab.diagnostic_contract import seal, write_private
from qwen_r9700_lab.forced_history import ForcedHistory
from run_natural_panel import MODEL, SERVER


CASES = ("short_csharp", "language_neutral")
VERIFIER_LOOKAHEAD = 8


def history_with_lookahead(prefix, committed):
    """Seal the observed trailing verifier work without extending the compared output."""
    suffix = tuple(committed)
    if not suffix:
        raise ValueError("held-out continuation must be nonempty")
    return ForcedHistory(tuple(prefix), suffix + (suffix[-1],) * VERIFIER_LOOKAHEAD)


def capture(root, reference, label, *, project_window=False, trace_offset=0, paired_admission=False, followup_offset=None, graph_coding=False):
    if graph_coding and (project_window or not paired_admission or followup_offset is not None):
        raise ValueError("forced graph coding requires paired admission and its own graph scope")
    cases = ("original_csharp", "compact_json") if graph_coding else CASES
    focal = cases[0]
    stock = load(reference)
    committed = {case: tuple(stock[case, 0]["token_ids"]) for case in cases}
    histories = {case: history_with_lookahead(stock[case, 0]["prompt_token_ids"], committed[case])
                 for case in cases}
    position = len(histories[focal].prefix)
    last = position + len(committed[focal]) - 2
    trace_position = position + trace_offset
    selected = [trace_position]
    if followup_offset is not None:
        selected.append(position + followup_offset)
    if selected != sorted(set(selected)) or not all(position <= row <= last for row in selected):
        raise ValueError("traced position must be inside the committed verifier window")
    owners = {case: token_hex(8) for case in cases}
    barrier = Barrier(len(owners))
    for case, key in owners.items():
        row = histories[case]
        write_private(root / "history" / f"{key}.json", seal(dict(prefix=row.prefix, suffix=row.suffix)))

    captures = root / "captures"
    if paired_admission:
        order = cases if label == "held-target" or graph_coding else tuple(reversed(cases))
        (captures / "ie024-paired-admission.json").write_text(
            json.dumps(["ie004-" + owners[case] for case in order])
        )
    if graph_coding:
        # Keep the frozen cohort owned until the verifier drains. Trailing
        # decisions are sealed separately and never counted in comparison.
        (captures / "ie024-graph-scope.json").write_text(json.dumps({
            "ie004-" + owners[case]: [len(plan.prefix), len(plan.prefix) + len(committed[case]) + 3]
            for case, plan in histories.items()
        }))
    else:
        (captures / "ie023-window.json").write_text(json.dumps(dict(positions=selected) if len(selected) > 1 else [trace_position, trace_position]))
        if project_window and label == "held-width3":
            (captures / "ie024-held-window.json").write_text(json.dumps([position, last]))
        # The launch driver passes a different label for each execution mode.
        trace = captures / "ie017-trace"
        trace.write_text(f"{label} ie004-{owners[focal]}\n")

    def complete(case):
        key, plan = owners[case], histories[case]
        barrier.wait(timeout=10)
        response = post(SERVER, "/v1/completions", dict(
            model=MODEL, prompt=list(plan.prefix), request_id="ie004-" + key,
            cache_salt=key, temperature=0, max_tokens=len(committed[case]), ignore_eos=True,
            return_token_ids=True,
        ))
        choice, = response["choices"]
        return dict(case=case, owner=key, exact=choice["token_ids"] == list(committed[case]),
                    history_sha256=plan.sha256, committed=len(choice["token_ids"]),
                    cached=response["usage"]["prompt_tokens_details"]["cached_tokens"])

    with ThreadPoolExecutor(max_workers=len(owners)) as pool:
        rows = list(pool.map(complete, cases))
    print(json.dumps(rows))
    return int(not all(row["exact"] and row["cached"] == 0 for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("label", choices=("held-target", "held-width3"))
    parser.add_argument("--project-window", action="store_true")
    parser.add_argument("--trace-offset", type=int, default=0)
    parser.add_argument("--paired-admission", action="store_true")
    parser.add_argument("--followup-offset", type=int)
    parser.add_argument("--graph-coding", action="store_true")
    args = parser.parse_args()
    raise SystemExit(capture(args.root, args.reference, args.label,
                             project_window=args.project_window, trace_offset=args.trace_offset,
                             paired_admission=args.paired_admission, followup_offset=args.followup_offset,
                             graph_coding=args.graph_coding))
