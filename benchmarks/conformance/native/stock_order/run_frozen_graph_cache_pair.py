"""Replay the sealed Key and Timestamp histories after real device-prefix hits."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from secrets import token_hex
from types import SimpleNamespace

from check_qwen4_host_kv_retention import post
from qwen_r9700_lab.diagnostic_contract import authenticate, seal, write_private
from run_qwen4_hostkv_repeatability import complete, reset
from run_short_forced_panel import history_with_lookahead


def run(root, witness_path, reference_path, *, own_key=False, committed=6):
    witness = json.loads(witness_path.read_text())
    authenticate(witness)
    reference, = (row for row in map(json.loads, reference_path.read_text().splitlines())
                  if (row["arm"], row["repeat"]) == ("device-b", 1))
    args = SimpleNamespace(endpoint="http://127.0.0.1:18746", model=witness["fixture"]["model"])
    peers = {}
    reset(args.endpoint, True)
    for index, case in enumerate(("key", "timestamp")):
        salt = token_hex(8)
        complete(args, witness["prompt_ids"]["primer"], salt)
        ids = reference["outputs"][index]["ids"][:committed]
        if len(ids) != committed:
            raise ValueError("frozen device reference does not contain the requested committed decisions")
        history = history_with_lookahead(witness["prompt_ids"]["peers"][index], ids)
        write_private(root / "history" / f"{salt}.json", seal(dict(prefix=history.prefix, suffix=history.suffix)))
        peers[case] = salt, history

    capture = root / "captures"
    (capture / "ie024-paired-admission.json").write_text(json.dumps([
        "ie004-" + peers[name][0] for name in ("timestamp", "key")
    ]))
    owned = ("timestamp", "key") if own_key else ("timestamp",)
    (capture / "ie024-graph-scope.json").write_text(json.dumps({
        "ie004-" + salt: [len(history.prefix), len(history.prefix) + committed + 3]
        for salt, history in (peers[case] for case in owned)
    }))

    def collect(case):
        salt, history = peers[case]
        reply = post(args.endpoint, "/v1/completions", dict(
            model=args.model, prompt=list(history.prefix), request_id="ie004-" + salt,
            cache_salt=salt, temperature=0, max_tokens=committed, ignore_eos=True, return_token_ids=True,
        ))
        choice, = reply["choices"]
        return dict(case=case, owner=salt, history_sha256=history.sha256,
                    exact=choice["token_ids"] == list(history.suffix[:committed]),
                    committed=len(choice["token_ids"]),
                    cached=reply["usage"]["prompt_tokens_details"]["cached_tokens"])

    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(collect, peers))
    print(json.dumps(rows))
    return int(not all(row["exact"] and row["committed"] == committed and row["cached"] == 10880 for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("witness", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--own-key", action="store_true")
    parser.add_argument("--committed", type=int, choices=(6, 12), default=6)
    args = parser.parse_args()
    raise SystemExit(run(args.root, args.witness, args.reference,
                         own_key=args.own_key, committed=args.committed))
