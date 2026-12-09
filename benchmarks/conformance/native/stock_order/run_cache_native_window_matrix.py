"""Replay captured four-row verifier inputs with device-only cache and fixed admission."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from secrets import token_hex
from types import SimpleNamespace

from check_qwen4_host_kv_retention import metric, post
from qwen_r9700_lab.diagnostic_contract import authenticate, private_json, seal, write_private
from qwen_r9700_lab.forced_history import ForcedHistory
from run_qwen4_hostkv_repeatability import complete, reset
from run_short_forced_panel import history_with_lookahead


# Trim only uncached peer rows. Keep the focal history and cache anchor fixed.
QSA_PEER_GEOMETRY_TRIM = 128


def plan(fixture, *, held_qsa_prompt=False, alternate_qsa_prompt=False, independent_qsa_prompt=False,
         peer_geometry_holdout=False):
    authenticate(fixture)
    baseline = fixture["waves"]["device-baseline"]
    later_peer = fixture["waves"]["host-altered-key"]["key"]
    cases = (
        ("baseline", baseline, ("key", "timestamp")),
        ("swap", baseline, ("timestamp", "key")),
        ("later-peer", {"key": later_peer, "timestamp": baseline["timestamp"]}, ("key", "timestamp")),
    )
    result = []
    for label, fixtures, order in cases:
        pair = {}
        for case in order:
            row = fixtures[case]
            native = row["native"]
            prefix = row["prompt"] + row["generated_before_window"]
            if held_qsa_prompt and case == "timestamp":
                from qsa_held_history import transform

                prefix = list(transform(prefix, baseline["key"]["prompt"][512:528],
                                        cached_tokens=10880, focal_position=10974, offset=10896))
                if alternate_qsa_prompt:
                    prefix = list(transform(prefix, baseline["key"]["prompt"][768:800],
                                            cached_tokens=10880, focal_position=11976, offset=11040))
                if independent_qsa_prompt:
                    prefix = list(transform(prefix, baseline["key"]["prompt"][1024:1048],
                                            cached_tokens=10880, focal_position=11976, offset=11120))
            start = len(prefix)
            window = native["input_ids"]
            if len(window) != 4 or native["positions"] != list(range(start, start + 4)):
                raise ValueError("captured verifier window and shifted prefix do not align")
            # The initial target decision supplies the pending token. The next
            # decode step receives the three retained native draft input IDs.
            suffix = window + [native["sampled_ids"][-1]]
            if peer_geometry_holdout and case == "key":
                trimmed = start - QSA_PEER_GEOMETRY_TRIM
                if trimmed <= 10880 or prefix[:10880] != fixture["primer"][:10880]:
                    raise ValueError("peer geometry holdout would alter the cached primer")
                prefix = prefix[:trimmed]
                start = trimmed
            history = history_with_lookahead(prefix, suffix)
            pair[case] = token_hex(8), history, start
        result.append((label, pair))
    return result


def run(root, fixture):
    plans = plan(fixture)
    args = SimpleNamespace(endpoint="http://127.0.0.1:18746", model=fixture["model"])
    capture = root / "captures"
    scope = {}
    for _, pair in plans:
        for salt, history, start in pair.values():
            write_private(root / "history" / f"{salt}.json",
                          seal(dict(prefix=history.prefix, suffix=history.suffix)))
            scope["ie004-" + salt] = [start, start + 3]
    with (capture / "ie024-graph-scope.json").open("x") as stream:
        json.dump(scope, stream)

    for label, pair in plans:
        reset(args.endpoint, True)
        for salt, _, _ in pair.values():
            complete(args, fixture["primer"], salt)
        before = metric(args.endpoint)
        admission = capture / "ie024-paired-admission.json"
        admission.write_text(json.dumps(["ie004-" + salt for salt, _, _ in pair.values()]))

        def collect(case):
            salt, history, start = pair[case]
            reply = post(args.endpoint, "/v1/completions", dict(
                model=args.model, prompt=list(history.prefix), request_id="ie004-" + salt,
                cache_salt=salt, temperature=0, max_tokens=5, ignore_eos=True, return_token_ids=True,
            ))
            choice, = reply["choices"]
            cached = reply["usage"]["prompt_tokens_details"]["cached_tokens"]
            if choice["token_ids"] != list(history.suffix[:5]) or cached != 10880:
                raise ValueError("forced native-window token or cache fidelity failed")
            return dict(case=case, owner=salt, history_sha256=history.sha256,
                        exact=True, committed=5, cached=cached, window_start=start)

        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                rows = list(pool.map(collect, pair))
        finally:
            admission.unlink(missing_ok=True)
        after = metric(args.endpoint)
        if any(before[key] != after[key] for key in ("loads", "external_hits", "preemptions")):
            raise ValueError("device-only replay observed host loads, external hits, or preemptions")
        print(json.dumps(dict(label=label, outputs=rows)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--natural", action="store_true",
                        help="generate native continuations from the sealed prefixes")
    parser.add_argument("--held-qsa-prompt", action="store_true",
                        help="select the retained competitive held-out Timestamp prefix")
    parser.add_argument("--verifier-wire", action="store_true",
                        help="retain bounded private token IDs for natural verifier custody")
    parser.add_argument("--sampling-seed", type=int,
                        help="use seeded sampling instead of the greedy control")
    parser.add_argument("--qsa-owner-audit", action="store_true",
                        help="publish the bounded prefill owner for a passive runner audit")
    parser.add_argument("--timing-repeats", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--alternate-qsa-prompt", action="store_true",
                        help="add the independent length-preserving QSA holdout replacement")
    parser.add_argument("--qsa-only-later-peer", action="store_true",
                        help="run only the sealed later-peer held-out wave")
    parser.add_argument("--independent-qsa-prompt", action="store_true",
                        help="apply the independently certified replacement to the alternate fixture")
    parser.add_argument("--qsa-peer-geometry-holdout", action="store_true",
                        help="trim 128 uncached Key rows without changing Timestamp")
    parser.add_argument("--qsa-packaged-owner",
                        help="fixed explicit Timestamp owner for one packaged wave")
    parser.add_argument("--qsa-packaged-placement", choices=("baseline", "swap", "later-peer"),
                        help="select the explicit owner wave for an installed backend trial")
    args = parser.parse_args()
    if args.qsa_packaged_placement and (not args.qsa_packaged_owner or args.qsa_only_later_peer):
        parser.error("choose a single packaged owner placement")
    if args.qsa_packaged_owner and not ((args.qsa_only_later_peer or args.qsa_packaged_placement)
                                       and args.qsa_peer_geometry_holdout and args.timing_repeats == 1):
        parser.error("a packaged owner requires one geometry holdout wave")
    if args.qsa_peer_geometry_holdout and not (args.natural and args.alternate_qsa_prompt):
        parser.error("the peer geometry holdout requires the natural alternate QSA fixture")
    if args.independent_qsa_prompt and not args.alternate_qsa_prompt:
        parser.error("the independent QSA prompt requires the alternate fixture")
    if args.qsa_only_later_peer and not args.alternate_qsa_prompt:
        parser.error("the one-wave witness requires the independent held-QSA prompt")
    if args.alternate_qsa_prompt and not args.held_qsa_prompt:
        parser.error("the alternate QSA prompt requires --held-qsa-prompt")
    if args.timing_repeats > 1 and not args.qsa_owner_audit:
        parser.error("timing repeats require the bounded QSA owner audit")
    if (args.verifier_wire or args.held_qsa_prompt or args.sampling_seed is not None) and not args.natural:
        parser.error("held QSA prompt, sampling and verifier wire options require --natural")
    if args.qsa_owner_audit and not (args.natural and args.held_qsa_prompt):
        parser.error("--qsa-owner-audit requires the natural held-QSA panel")
    fixture = private_json(args.fixture)
    if args.natural:
        from run_cached_qsa_natural import run as run_natural

        plans = plan(fixture, held_qsa_prompt=args.held_qsa_prompt,
                     alternate_qsa_prompt=args.alternate_qsa_prompt,
                     independent_qsa_prompt=args.independent_qsa_prompt,
                     peer_geometry_holdout=args.qsa_peer_geometry_holdout)
        placement = "later-peer" if args.qsa_only_later_peer else args.qsa_packaged_placement
        if placement:
            plans = [wave for wave in plans if wave[0] == placement]
        run_natural(args.root, fixture["model"], fixture["primer"], plans,
                    verifier_wire=args.verifier_wire, seed=args.sampling_seed,
                    owner_audit=args.qsa_owner_audit, repeats=args.timing_repeats,
                    peer_geometry_holdout=args.qsa_peer_geometry_holdout,
                    packaged_owner=args.qsa_packaged_owner)
    else:
        run(args.root, fixture)
