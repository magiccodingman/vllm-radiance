"""Generate deterministic, synthetic Muse forced histories. Keep calibration separate."""

import hashlib
import json
import os
import random
from pathlib import Path

from tokenizers import Tokenizer

TOKENIZER = (
    Path(os.environ["RAD_TOKENIZER_ROOT"])
    / "Muse-Glimmer-1.5-30B-INT4-a40eef96/tokenizer.json"
)
MARKER = "<|start|>assistant to=user<|message|>"


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False).ids


def split(tok, prompt):
    prefix, marker, answer = prompt.rpartition(MARKER)
    if not prefix or not marker or not answer:
        raise ValueError("Missing assistant answer")
    ids = encode(tok, prompt)
    start = len(encode(tok, prefix + marker))
    if ids[:start] != encode(tok, prefix + marker) or ids[start:] != encode(
        tok, answer
    ):
        raise ValueError("Unstable answer boundary")
    return ids, start


def examples():
    rng = random.Random(291184)
    for i in range(20):
        n, d, p = rng.randrange(54, 213), rng.randrange(3, 13), rng.randrange(15, 48)
        yield (
            "math",
            (
                f"A shop ships {n} boxes of {d} notebooks. Each notebook sells for {p} cents. "
                f"The carrier damages {d + 1} notebooks, and the buyer gets a full refund for each. "
                "How much does the shop keep in dollars? Show your arithmetic."
            ),
            (
                f"The shipment contained {n} × {d} = {n * d} notebooks. After refunds, "
                f"the buyer paid for {n * d} − {d + 1} = {n * d - d - 1} notebooks. "
                f"That leaves {(n * d - d - 1) * p} cents at {p} cents apiece, "
                f"or ${(n * d - d - 1) * p / 100:.2f}."
            ),
        )
        key = rng.choice(["path", "user", "project", "ticket", "region", "site"])
        field = rng.choice(["cost", "units", "hours", "count", "views"])
        yield (
            "coding",
            (
                f"Write a Python function totals(rows) that sums the {field} field by {key}. "
                f"Skip rows with {field} below {d}. Return a plain dict. Include a test."
            ),
            (
                f"```python\ndef totals(rows):\n    result = {{}}\n    for row in rows:\n"
                f"        value = row['{field}']\n        if value >= {d}:\n"
                f"            key = row['{key}']\n            result[key] = result.get(key, 0) + value\n"
                f"    return result\n\nassert totals([{{'{key}': 'A', '{field}': x}} "
                f"for x in [{d - 1}, {d}, {n}]]) == {{'A': {d + n}}}\n```"
            ),
        )
        code = f"MX-{n}-{i}"
        yield (
            "tools",
            (
                f"Emit only a JSON object for a call to lookup_stock with arguments sku, "
                f"min_units (integer), and locations (array of strings). Check {code} in "
                f"warehouses L{d} and R{p} for at least {n} units. Do not place an order."
            ),
            json.dumps(
                {
                    "name": "lookup_stock",
                    "arguments": {
                        "sku": code,
                        "min_units": n,
                        "locations": [f"L{d}", f"R{p}"],
                    },
                }
            ),
        )
        yield (
            "agent",
            (
                f"Write the next shift's handoff. Ticket {code} requests a database migration. "
                f"The staging dry run passed on revision {p}, then a maintainer changed "
                f"the schema in revision {p + 1}. Backup B{n} exists but its restore check is pending. "
                "Production requires a successful dry run of the exact revision, a tested backup, "
                "and written approval. No approval is recorded. What should happen next?"
            ),
            (
                f"Keep production on hold for {code}. Repeat the staging dry run on revision {p + 1} "
                f"because the earlier pass covered revision {p}. Verify that backup B{n} restores "
                "successfully, attach both results to the ticket, and request written approval "
                "before starting the migration."
            ),
        )
    places = ["Maple", "Haven", "Cedar", "Brook", "Fern", "Oak", "Hill", "Spring"]
    events = [
        "pottery class",
        "piano recital",
        "bird walk",
        "reading group",
        "garden tour",
    ]
    for i in range(5):
        notes = []
        for j in range(115):
            event = rng.choice(events)
            place = rng.choice(places)
            seats, hour = rng.randrange(10, 81), rng.randrange(9, 19)
            notes.append(
                f"On day {j + 1}, the {event} at {place} Hall begins at {hour}:00. "
                f"The organizers reserved {seats} seats for visitors."
            )
            if j == i * 27 + 3:
                query = f"Where and when is the {event} on day {j + 1}? Include the visitor capacity."
                response = (
                    f"The {event} on day {j + 1} starts at {hour}:00 at {place} Hall. "
                    f"There are {seats} seats for visitors."
                )
        yield (
            "retrieval",
            "Use this community bulletin.\n" + "\n".join(notes) + "\n" + query,
            response,
        )


def calibration():
    rng = random.Random(771902)
    for i in range(15):
        readings = [rng.randrange(200, 790) for _ in range(70)]
        yield (
            "calibration",
            (
                f"Summarize the range of these sensor readings from buoy {i} in millimeters. "
                + ", ".join(map(str, readings))
            ),
            (
                f"Buoy {i} recorded a low of {min(readings)} mm and a high of {max(readings)} mm. "
                f"The difference between the two readings is {max(readings) - min(readings)} mm."
            ),
        )


def write(tok, path, cases):
    total = scored = 0
    with path.open("x") as out:
        for i, (domain, user, answer) in enumerate(cases):
            prompt = "<|start|>user<|message|>" + user + "<|eot|>" + MARKER + answer
            ids, start = split(tok, prompt)
            tail = len(ids) - start
            total += len(ids)
            scored += tail
            print(
                json.dumps(
                    {"prompt": prompt, "score_tail": tail, "source": f"{domain}.{i}"}
                ),
                file=out,
            )
    print(path, "tokens", total, "answer rows", scored)


def development():
    rng = random.Random(120058)
    for i in range(12):
        entries = []
        for j in range(42):
            part = f"PN{rng.randrange(1000, 9999)}"
            bay = rng.randrange(10, 80)
            staff = rng.choice(["Mina", "Aaron", "Ken", "Liz", "Jon", "Rosa"])
            entries.append(f"Scan {j + 1} | {part} | depot {bay} | clerk {staff}")
            if j == 3 * i:
                query = f"Which parcel appears at scan {j + 1}? Return an XML element with its depot and clerk attributes."
                answer = f'<parcel depot="{bay}" clerk="{staff}">{part}</parcel>'
        yield "dispatch", "\n".join(entries + [query]), answer
        days = rng.randrange(3, 27)
        yield (
            "sql",
            (
                f"Table rentals_{i} has columns id, member_id and overdue_days. Give SQL that "
                f"lists distinct member IDs in ascending order for loans overdue by more than {days} days."
            ),
            (
                f"SELECT DISTINCT member_id\nFROM rentals_{i}\nWHERE overdue_days > {days}\nORDER BY member_id ASC;"
            ),
        )
        red, blue = rng.sample(range(11, 46), 2)
        a, b = rng.sample(range(51, 97), 2)
        yield (
            "weighted",
            (
                f"Section A has {red} students averaging {a} points and B has {blue} averaging {b}. "
                "What is the combined mean to two decimals? Explain how to weight each group."
            ),
            (
                f"Multiply each section mean by its enrollment. In total, the students earned "
                f"{red} × {a} + {blue} × {b} = {red * a + blue * b} points. "
                f"Divide by {red + blue} students to get {(red * a + blue * b) / (red + blue):.2f} points."
            ),
        )


def manifest(tok):
    result = {}
    owners = {}
    for split_name, filename in [
        ("calibration", "calibration.jsonl"),
        ("development", "development.jsonl"),
        ("validation", "heldout.jsonl"),
    ]:
        raw = Path(filename).read_bytes()
        total = scored = 0
        rows = raw.splitlines()
        for line in rows:
            row = json.loads(line)
            ids, start = split(tok, row["prompt"])
            if len(ids) - start != row["score_tail"]:
                raise ValueError(
                    "Tail includes non-answer tokens or omits answer tokens"
                )
            total += len(ids)
            scored += row["score_tail"]
            for key in [
                ("source", row["source"]),
                ("domain", row["source"].split(".")[0]),
                ("prefix", tuple(ids[:start])),
                ("answer", tuple(ids[start:])),
            ]:
                if owners.setdefault(key, split_name) != split_name:
                    raise ValueError(f"Shared {key[0]} across splits")
        result[split_name] = {
            "file": filename,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "documents": len(rows),
            "tokens": total,
            "answer_rows": scored,
        }
    return {
        "tokenizer_sha256": hashlib.sha256(TOKENIZER.read_bytes()).hexdigest(),
        "splits": result,
    }


if __name__ == "__main__":
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    write(tokenizer, Path("heldout.jsonl"), examples())
    write(tokenizer, Path("calibration.jsonl"), calibration())
    write(tokenizer, Path("development.jsonl"), development())
    Path("quality_manifest.json").write_text(
        json.dumps(manifest(tokenizer), indent=2) + "\n"
    )
