"""Run paired native continuations on a fixed cached QSA prompt panel."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
import re
from pathlib import Path
from secrets import token_hex
from time import perf_counter
from types import SimpleNamespace

from check_qwen4_host_kv_retention import metric, post
from run_qwen4_hostkv_repeatability import complete, reset


def run(root, model, primer, plans, *, verifier_wire=False, seed=None, owner_audit=False, repeats=1,
        peer_geometry_holdout=False, packaged_owner=None):
    args = SimpleNamespace(endpoint="http://127.0.0.1:18746", model=model)
    captures = root / "captures"
    if packaged_owner is not None and (
        not re.fullmatch(r"ie023-[a-f0-9]{32}", packaged_owner) or len(plans) != 1 or repeats != 1
    ):
        raise ValueError("packaged scope requires one valid owner in one wave")
    batches = [(label, [(case, packaged_owner if case == "timestamp" and packaged_owner
                         else "ie023-" + token_hex(16), list(history.prefix))
                        for case, (_, history, _) in pair.items()]) for label, pair in plans]

    def digest(value):
        return sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()

    scope = {owner: [len(prefix), len(prefix) + 12]
             for _, batch in batches for _, owner, prefix in batch}
    with (captures / "ie024-graph-scope.json").open("x") as stream:
        json.dump(scope, stream)
    marker = "ie025-qsa-peer-geometry.json" if peer_geometry_holdout else "ie025-qsa-prefill-owner.json"
    waves = [(repeat, label, batch) for repeat in range(repeats)
             for label, batch in batches[repeat % len(batches):] + batches[:repeat % len(batches)]]
    for repeat, label, batch in waves:
        reset(args.endpoint, True)
        for _, owner, _ in batch:
            complete(args, primer, owner)
        before = metric(args.endpoint)
        owner_scope = captures / marker
        if owner_audit:
            focal, = [owner for case, owner, _ in batch if case == "timestamp"]
            with owner_scope.open("x") as out:
                json.dump({focal: [10880, 12303]}, out)
        admission = captures / "ie024-paired-admission.json"
        with admission.open("x") as out:
            json.dump([owner for _, owner, _ in batch], out)

        def collect(item):
            case, owner, prefix = item
            sampling = dict(temperature=0)
            if seed is not None:
                sampling = dict(temperature=0.7, top_p=0.9,
                                seed=seed + int(case == "key"))
            reply = post(args.endpoint, "/v1/completions", dict(
                model=model, prompt=prefix, request_id=owner, cache_salt=owner,
                max_tokens=8, return_token_ids=True, logprobs=5, **sampling,
            ))
            choice, = reply["choices"]
            cached = reply["usage"]["prompt_tokens_details"]["cached_tokens"]
            if cached != 10880 or not choice["token_ids"]:
                raise ValueError("natural replay did not preserve cache anchor or emit tokens")
            if verifier_wire:
                path = root / "evidence" / f"wire-{owner}.json"
                descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                with os.fdopen(descriptor, "w") as evidence:
                    json.dump(dict(prompt=prefix, tokens=choice["token_ids"], usage=reply["usage"]), evidence)
            return dict(case=case, owner=owner, prompt_sha256=digest(prefix),
                        token_sha256=digest(choice["token_ids"]), text_sha256=digest(choice["text"]),
                        committed=len(choice["token_ids"]), cached=cached,
                        finish=choice["finish_reason"],
                        **({"sampling": sampling} if seed is not None else {}))

        started = perf_counter()
        try:
            with ThreadPoolExecutor(max_workers=2) as executor:
                outputs = list(executor.map(collect, batch))
            wall = perf_counter() - started
        finally:
            admission.unlink(missing_ok=True)
            if owner_audit:
                owner_scope.unlink(missing_ok=True)
        after = metric(args.endpoint)
        if any(before[key] != after[key] for key in ("loads", "external_hits", "preemptions")):
            raise ValueError("natural replay observed external cache activity or preemption")
        receipt = dict(label=label, outputs=outputs)
        if repeats > 1:
            receipt.update(repeat=repeat, wall_seconds=wall)
        print(json.dumps(receipt), flush=True)
