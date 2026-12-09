"""Bracket the archived marked control with same-prompt unmarked requests."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

from qwen38_mtp_wire_capture import BASE, FIXTURES, complete, digest


def marked(prompt):
    payload = dict(model="qwen38-ie026", prompt=prompt, temperature=0, seed=17,
                   max_tokens=48, ignore_eos=True, return_token_ids=True,
                   return_tokens_as_token_ids=True, logprobs=5,
                   request_id="ie026-native-verifier")
    request = Request(f"{BASE}/v1/completions", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=180) as response:
        choice, = json.load(response)["choices"]
    if choice["finish_reason"] != "length":
        raise ValueError("Marked control did not reach the declared output extent")
    return dict(ids=choice["token_ids"], top=choice["logprobs"]["top_logprobs"],
                chosen=choice["logprobs"]["token_logprobs"])


def compare(actual, expected):
    if set(actual) != set(expected) or any(len(actual[k]) != 48 for k in expected):
        raise ValueError("Unexpected control response fields or extent")
    return {name: {"exact": actual[name] == values,
                   "first_difference": next((i for i, (a, b) in enumerate(
                       zip(actual[name], values, strict=True)) if a != b), None)}
            for name, values in expected.items()}


def run(output, archive, frozen, family_sentinel=None):
    prompt = FIXTURES[0]
    key = digest(prompt)
    expected = json.loads((archive / "control.private.json").read_text())[key]["initial"]
    baseline = json.loads(frozen.read_text())
    if baseline["fixture_digest"] != key:
        raise ValueError("Archived marked response used a different fixture")
    with output.open("x", buffering=1) as stream:
        before = complete(prompt)[1]
        stream.write(json.dumps(dict(arm="before", sha256=digest(before),
                                     versus_archive=compare(before, expected))) + "\n")
        arms = ("marked",) if family_sentinel is None else ("off", "on", "on", "off")
        for arm in arms:
            if family_sentinel is not None:
                family_sentinel.unlink(missing_ok=True)
                if arm == "on":
                    family_sentinel.touch(exist_ok=False)
            try:
                traced = marked(prompt)
            finally:
                if family_sentinel is not None:
                    family_sentinel.unlink(missing_ok=True)
            stream.write(json.dumps(dict(arm=arm, sha256=digest(traced),
                                         versus_archive=compare(traced, expected),
                                         matches_frozen=digest(traced) == baseline["candidate_sha256"])) + "\n")
        after = complete(prompt)[1]
        stream.write(json.dumps(dict(arm="after", sha256=digest(after),
                                     versus_archive=compare(after, expected),
                                     versus_before=compare(after, before))) + "\n")


def assess_toggle(root, *, layer7_cache=False):
    responses = [json.loads(line) for line in (root / "fidelity.jsonl").read_text().splitlines()]
    arms = ("off", "on", "on", "off")
    if tuple(row["arm"] for row in responses) != ("before", *arms, "after"):
        raise ValueError("Incomplete observer toggle response sequence")
    responses_stock_exact = all(
        all(field["exact"] for field in row["versus_archive"].values())
        for row in (responses[0], responses[-1])
    )
    marked = responses[1:-1]
    ranks = []
    for rank in (0, 1):
        capture = root / "capture/control"
        evidence = {}
        for label in ("gdn0", "layers"):
            path = capture / f"{label}-rank{rank}.jsonl"
            raw = path.read_bytes()
            records = list(map(json.loads, raw.splitlines()))
            evidence[label] = ([row for row in records if 14 in row["positions"]],
                               sha256(raw).hexdigest())
        states, state_hash = evidence["gdn0"]
        layers, layer_hash = evidence["layers"]
        if len(states) != len(arms) or len(layers) != len(arms):
            raise ValueError("Missing or additional focal records in the toggle run")
        per_arm = []
        for mode, state, layer in zip(arms, states, layers, strict=True):
            if any(state[k] != layer[k] for k in ("rank", "step", "positions")) or state["rank"] != rank:
                raise ValueError("Toggle artifacts disagree on worker execution")
            family = state["states"].pop("attention_family", None)
            if (family is None) != (mode == "off") or (
                    family is not None and (set(family) != {"7", "11"} or any(
                        set(sites) != {"qkv", "core", "output"} for sites in family.values()))):
                raise ValueError("Worker probe admission did not match the requested toggle")
            receipt = dict(arm=mode, positions=layer["positions"],
                           decoder_sha256=digest(layer["layers"]))
            if layer7_cache:
                cache = state["states"].pop("layer7_logical_kv", None)
                geometry = state["states"].pop("layer7_cache_geometry", None)
                if (cache is None) != (mode == "off") or (geometry is None) != (mode == "off"):
                    raise ValueError("Layer-seven cache observation did not follow the toggle")
                if cache is not None:
                    if (geometry != {"query_rows": 1, "focal_local_row": 0, "sequence_length": 15}
                            or cache["length"] != 15 or len(cache["scales"]) != 2
                            or any(len(cache[key]) != cache["length"] for key in ("keys", "values"))):
                        raise ValueError("Layer-seven target-only cache geometry changed")
                    receipt["layer7_cache_sha256"] = digest(cache)
                    receipt["layer7_geometry"] = geometry
            receipt["base_state_sha256"] = digest(state["states"])
            per_arm.append(receipt)
        ranks.append(dict(rank=rank, state_trace_sha256=state_hash, layer_trace_sha256=layer_hash,
                          arms=per_arm))
    return dict(run=root.name, image=(root / "target/image-id.txt").read_text().strip(),
                responses=responses, worker_admission=ranks,
                stock_exact=responses_stock_exact,
                off_frozen_exact=all(marked[i]["matches_frozen"] for i in (0, 3)),
                on_frozen_exact=all(marked[i]["matches_frozen"] for i in (1, 2)),
                off_repeat_exact=marked[0]["sha256"] == marked[3]["sha256"],
                on_repeat_exact=marked[1]["sha256"] == marked[2]["sha256"])


def qualify_layer7_control(root, frozen):
    audit = assess_toggle(root, layer7_cache=True)
    if (audit["image"] != frozen["image"] or audit["responses"] != frozen["responses"]
            or not all(audit[key] for key in ("stock_exact", "off_frozen_exact",
                                             "on_frozen_exact", "off_repeat_exact", "on_repeat_exact"))):
        raise ValueError("Layer-seven probe changed the archived target-only responses")
    for rank, expected in zip(audit["worker_admission"], frozen["worker_admission"], strict=True):
        if rank["rank"] != expected["rank"]:
            raise ValueError("Layer-seven probe changed worker identity")
        for arm, reference in zip(rank["arms"], expected["arms"], strict=True):
            if any(arm[key] != reference[key] for key in
                   ("arm", "positions", "base_state_sha256", "decoder_sha256")):
                raise ValueError("Layer-seven probe changed the frozen decoder or state trace")
        if rank["arms"][1]["layer7_cache_sha256"] != rank["arms"][2]["layer7_cache_sha256"]:
            raise ValueError("Layer-seven cache changed between the two enabled requests")
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "archive", "frozen"):
        parser.add_argument(name, type=Path, nargs="?")
    parser.add_argument("--assess-toggle", type=Path)
    parser.add_argument('--family-sentinel', type=Path)
    parser.add_argument("--layer7-reference", type=Path)
    args = parser.parse_args()
    if args.layer7_reference is not None and args.assess_toggle is None:
        parser.error("--layer7-reference requires --assess-toggle")
    if args.assess_toggle is not None:
        if any(x is not None for x in (args.output, args.archive, args.frozen, args.family_sentinel)):
            parser.error("--assess-toggle is independent of run arguments")
        audit = (assess_toggle(args.assess_toggle) if args.layer7_reference is None else
                 qualify_layer7_control(args.assess_toggle, json.loads(args.layer7_reference.read_text())))
        print(json.dumps(audit, indent=2))
    elif None in (args.output, args.archive, args.frozen):
        parser.error("output, archive and frozen are required to run")
    else:
        run(args.output, args.archive, args.frozen, args.family_sentinel)
