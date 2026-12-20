"""Exercise both authenticated TP1 tiles under the independent exact check."""
import argparse
import json
from pathlib import Path

from check_qwen4_packaged_natural import MODEL, TASKS, digest, request


SITES = {"main_qkv": 4608, "gdn_qkvz": 6144}
PLAN = tuple((tag, task, mode) for tag, (task, mode) in enumerate(
    ((task, mode) for task in TASKS for mode in ("stock", "check")), 2601))


def run(root):
    results = []
    for tag, task, mode in PLAN:
        body = dict(model=MODEL, prompt=TASKS[task][0], temperature=0, seed=125,
                    max_tokens=8, ignore_eos=True, return_token_ids=True,
                    request_id=f"ie026-mhm-{mode}-{tag}")
        with request("/v1/completions", body) as response:
            data = json.load(response)
        row, = data["choices"]
        if row["finish_reason"] != "length" or len(row["token_ids"]) != 8:
            raise ValueError("Unexpected TP1 response extent")
        results.append(dict(tag=tag, task=task, mode=mode, rows=data["usage"]["prompt_tokens"],
                            token_sha256=digest(row["token_ids"]), text_sha256=digest(row["text"])))
    with (root / "tp1-check.json").open("x") as out:
        json.dump(results, out, indent=2)


def assess(root, *, eager_reference=None):
    responses = json.loads((root / "tp1-check.json").read_text())
    if [(row["tag"], row["task"], row["mode"]) for row in responses] != list(PLAN):
        raise ValueError("TP1 response plan changed")
    rows = {row["tag"]: row for row in responses}
    files = list((root / "capture").glob("rank*.jsonl"))
    if {path.name for path in files} != {"rank0.jsonl"}:
        raise ValueError("Expected one TP1 rank receipt")
    events = [json.loads(line) for line in files[0].read_text().splitlines()]
    seen = set()
    for event in events:
        tag = int(event["request"].split("-")[4])
        row = rows[tag]
        site = event["site"]
        key = tag, site
        if (event["rank"] != 0 or event["rows"] != row["rows"] or event["mode"] != row["mode"]
                or event["graph_mode"] != "NONE" or site not in SITES or key in seen):
            raise ValueError("Unexpected TP1 projection dispatch")
        if row["mode"] == "check" and (
                event["tp_size"] != 1 or event["tile_widths"] != [SITES[site]] * 2
                or event["exact_crosscheck"] is not True):
            raise ValueError("TP1 did not authenticate both tiles against the exact route")
        seen.add(key)
    if seen != {(tag, site) for tag in rows for site in SITES}:
        raise ValueError("Incomplete TP1 projection receipts")
    result = dict(run=root.name, image=(root / "target/image-id.txt").read_text().strip(),
                  responses=responses, projection_events=events)
    if eager_reference is not None:
        reference = json.loads(eager_reference.read_text())
        if reference["image"] != result["image"] or reference["responses"] != responses:
            raise ValueError("TP1 FULL response differed from its frozen eager control")
        telemetry = json.loads((root / "full-replay-telemetry.json").read_text())
        expected = {("FULL", 1): 7 * len(responses)}
        for row in responses:
            key = "NONE", row["rows"]
            expected[key] = expected.get(key, 0) + 1
        observed = {(row["mode"], row["unpadded"]): row["iterations"] for row in telemetry
                    if row["unpadded"] == row["padded"] and row["padding"] == 0}
        if len(observed) != len(telemetry) or observed != expected:
            raise ValueError("TP1 FULL runtime geometry did not match the response panel")
        result.update(eager_reference=eager_reference.name, eager_wire_exact=True, runtime=telemetry)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--assess", action="store_true")
    parser.add_argument("--eager-reference", type=Path)
    args = parser.parse_args()
    if args.assess:
        print(json.dumps(assess(args.root, eager_reference=args.eager_reference), indent=2))
    else:
        run(args.root)
