"""Bind native scheduler and verifier records to sealed request witnesses."""

import argparse
import ast
from hashlib import sha256
import json
from collections import defaultdict
from pathlib import Path
import re

from .diagnostic_contract import DiagnosticError, authenticate, digest, private_json, seal, write_private

SCHEDULE = "Radiance restore schedule "
VERIFIER = "Radiance verifier raw "


def exact_native_id(native, external):
    return bool(re.fullmatch(r"(?:(?:chat)?cmpl-)?" + re.escape(external) + r"-(?:0-)?[a-f0-9]{8}", native))


def require_emitted_coverage(response, owned):
    """Require a logit row for each emitted token and its causal predecessor."""
    first = response["usage"]["prompt_tokens"] - 1
    emitted = response["tokens"]
    observed = {(row["position"], row["consumed"]) for row in owned}
    if first < 0 or not emitted or not any(position == first for position, _ in observed):
        raise ValueError("natural raw verifier receipt lacks the first emitted position")
    expected = {(first + offset, token) for offset, token in enumerate(emitted[:-1], 1)}
    if not expected <= observed:
        raise ValueError("natural raw verifier receipt lacks an emitted causal predecessor")
    return len(emitted)


def emitted_target_observations(case, surface, prompt, response, owned):
    """Bind each full score or head fingerprint to its exact emitted prefix."""
    from .diagnostic_contract import require_sha
    from .invariance_screen import TargetObservation

    tokens = response["tokens"]
    if len(prompt) != response["usage"]["prompt_tokens"] or require_emitted_coverage(response, owned) != len(owned):
        raise DiagnosticError("emitted target coverage does not match the sealed prompt")
    selected = []
    for i, row in enumerate(owned):
        prefix = [*prompt, *tokens[:i]]
        if row["position"] != len(prefix) - 1 or row["consumed"] != prefix[-1]:
            raise DiagnosticError("emitted target row does not consume the sealed prefix")
        history = sha256(json.dumps(prefix, separators=(",", ":")).encode()).hexdigest()
        selected.append(TargetObservation(f"{case}:position{row['position']}", surface, history,
                                          require_sha(row["sha256"])))
    return selected



def require_execution_mode_coverage(records, owners, expected):
    """Require exact runner-selected modes at every owned position."""
    actual = {owner: {} for owner in owners}
    for record in records:
        for owner, positions in record["positions"].items():
            if owner not in actual:
                raise DiagnosticError(f"unexpected execution owner {owner!r}")
            for position in positions:
                if type(position) is not int or position in actual[owner]:
                    raise DiagnosticError(f"invalid or duplicate execution position for {owner!r}")
                actual[owner][position] = record["mode"]
    for owner, positions in actual.items():
        if positions != expected:
            differing = sorted(key for key in positions.keys() | expected.keys()
                               if positions.get(key) != expected.get(key))
            raise DiagnosticError(f"execution modes differ for {owner!r} at positions {differing[:8]}")
    return {owner: {mode: sum(value == mode for value in positions.values())
                    for mode in sorted(set(expected.values()))}
            for owner, positions in actual.items()}


def committed_verifier_row(row):
    positions, inputs = row["positions"], row["input_ids"]
    count, sampled = row["num_sampled"], row["sampled_ids"]
    if (not positions or len(positions) != len(inputs)
            or positions != list(range(positions[0], positions[0] + len(positions)))
            or type(count) is not int or not 1 <= count <= min(len(positions), len(sampled))):
        raise DiagnosticError("invalid verifier row or commit geometry")
    # The unused sampler buffer slots can contain arbitrary values.
    committed = sampled[:count]
    accepted = count - 1
    proposals = inputs[1:]
    if committed[:accepted] != proposals[:accepted]:
        raise DiagnosticError("committed draft prefix does not match verifier inputs")
    return {
        **row, "sampled_ids": committed, "proposed_ids_from_input": proposals,
        "accepted_draft_count": accepted, "rejected_draft_count": len(proposals) - accepted,
    }


def committed_position_row(rows, position):
    """Locate the unique commit, ignoring overlapping rejected draft rows."""
    matches = [
        (row, offset)
        for row in rows
        for offset, token_position in enumerate(row["positions"][:row["num_sampled"]])
        if token_position == position
    ]
    if len(matches) != 1:
        raise DiagnosticError("missing or ambiguous committed verifier row at decision position")
    return matches[0]


def load_steps(path):
    scheduled = []
    verifier = defaultdict(list)
    with path.open() as stream:
        for line in stream:
            if SCHEDULE in line:
                rows = ast.literal_eval(line.split(SCHEDULE, 1)[1].strip())
                if not isinstance(rows, list) or not rows:
                    raise DiagnosticError("invalid scheduler trace line")
                scheduled.append(rows)
            elif VERIFIER in line:
                row = ast.literal_eval(line.split(VERIFIER, 1)[1].strip())
                verifier[row["request"]].append(committed_verifier_row(row))
    return scheduled, verifier


def request_telemetry(external, peer, scheduled, verifier):
    candidates = {r["request"] for rows in scheduled for r in rows
                  if exact_native_id(r["request"], external)}
    if len(candidates) != 1:
        raise DiagnosticError("missing or ambiguous native scheduler request")
    native, = candidates
    if any(row["request"] == native and row["scheduled"] <= 0
           for step in scheduled for row in step):
        raise DiagnosticError("invalid scheduled token geometry")
    steps = []
    for rows in scheduled:
        if any(row["request"] == native for row in rows):
            if sum(row["request"] == native for row in rows) != 1:
                raise DiagnosticError("duplicate request in scheduler step")
            steps.append({
                "rows": rows,
                "peer_co_scheduled": any(exact_native_id(row["request"], peer) for row in rows),
            })
    return {"request": native, "schedule": steps, "verifier_rows": verifier.get(native, [])}


def attach(witness, target_log, verifier_log):
    authenticate(witness)
    if witness.get("schema") != "radiance/natural-failure/v1" or not witness["failures"]:
        raise DiagnosticError("expected a natural failure witness")
    logs = {"target": load_steps(target_log), "verifier": load_steps(verifier_log)}
    failures = []
    for row in witness["failures"]:
        mode = row["comparison"]
        routes = {
            "target_vs_verifier": ("target", "verifier"),
            "target_repeatability": ("target", "target"),
            "verifier_repeatability": ("verifier", "verifier"),
        }
        if mode not in routes:
            raise DiagnosticError("witness has no explicit execution-arm binding")
        peers = []
        index = row["request_index"]
        for side, lane in zip(("left", "right"), routes[mode], strict=True):
            ids = row[f"{side}_request_ids"]
            if len(ids) != 2 or not all(isinstance(i, str) and i for i in ids) or ids[0] == ids[1]:
                raise DiagnosticError("witness does not identify distinct peer requests")
            peers.append(request_telemetry(ids[index], ids[1-index], *logs[lane]))
        failures.append({"comparison": mode, "request_index": index, "left": peers[0], "right": peers[1]})
    return seal({
        "schema": "radiance/natural-telemetry/v1",
        "witness_sha256": witness["sha256"],
        "scheduler_content_sha256": [digest(logs[key][0]) for key in ("target", "verifier")],
        "failures": failures,
        "coverage": {"physical_cache_ownership": False, "draft_token_ids_from_scheduler": False,
                     "note": "native counts, positions, raw top logits and sampled rows when logged"},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("witness", "target_log", "verifier_log", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    write_private(args.output, attach(private_json(args.witness), args.target_log, args.verifier_log))


if __name__ == "__main__":
    main()


def owned_prefill_pair(owners, native_requests, starts, positions, *, tokens):
    """Prove exact physical ownership for a bounded full-prefill pair."""
    if len(owners) != 2 or len(set(owners)) != 2 or type(tokens) is not int or tokens <= 0:
        raise DiagnosticError("invalid planned prefill ownership")
    if len(native_requests) != 2 or len(set(native_requests)) != 2:
        raise DiagnosticError("prefill pair requires two distinct scheduled requests")
    resolved = []
    for native in native_requests:
        matches = [owner for owner in owners if exact_native_id(native, owner)]
        if len(matches) != 1:
            raise DiagnosticError("prefill batch contains unplanned or ambiguous ownership")
        resolved.append(matches[0])
    if tuple(resolved) != tuple(owners):
        raise DiagnosticError("prefill owner order changed")
    if tuple(starts) != (0, tokens, 2 * tokens):
        raise DiagnosticError("prefill pair has unexpected physical row boundaries")
    if tuple(positions) != tuple(range(tokens)) * 2:
        raise DiagnosticError("prefill pair is padded, cached or missing prompt rows")
    return {owner: (index * tokens, (index + 1) * tokens) for index, owner in enumerate(owners)}
