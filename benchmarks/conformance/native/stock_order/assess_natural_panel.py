"""Summarize repeatability and the first natural token difference without raw text."""
import json
from pathlib import Path
import sys

from check_qwen4_mtp_parity import PROMPTS, TRIALS, load

FIELDS = ("prompt_token_ids", "token_ids", "text", "finish_reason")


def reported_top_margin(choice, offset):
    logprobs = choice.get("logprobs") or {}
    top = logprobs.get("top_logprobs") or []
    if offset is None or offset >= len(top) or not top[offset]:
        return None
    best = sorted(top[offset].values(), reverse=True)
    return best[0] - best[1] if len(best) > 1 else None


def difference(reference, candidate):
    columns = [field for field in FIELDS if reference[field] != candidate[field]]
    ref_ids, new_ids = reference["token_ids"], candidate["token_ids"]
    first = next((i for i, pair in enumerate(zip(ref_ids, new_ids)) if pair[0] != pair[1]), None)
    if first is None and len(ref_ids) != len(new_ids):
        first = min(len(ref_ids), len(new_ids))
    return dict(fields=columns, first_output_token_index=first,
                reference_output_tokens=len(ref_ids), candidate_output_tokens=len(new_ids),
                reported_top_margin=[reported_top_margin(item, first) for item in (reference, candidate)])


def assess(root):
    stock = load(root / "stock.jsonl")
    outcome = {}
    for mode in ("stock", "clean", "width1", "width3"):
        path = root / f"{mode}.jsonl"
        if not path.is_file() or not (root / f"{mode}-geometry.json").is_file():
            continue
        rows = load(path)
        outcome[mode] = dict(
            repeatability={name: [difference(rows[name, 0], rows[name, trial])
                                  for trial in TRIALS if trial] for name in PROMPTS},
            stock_comparison={name: [difference(stock[name, trial], rows[name, trial])
                                     for trial in TRIALS] for name in PROMPTS},
            geometry=json.loads((root / f"{mode}-geometry.json").read_text()),
        )
    return outcome


if __name__ == "__main__":
    print(json.dumps(assess(Path(sys.argv[1])), indent=2))
