"""Original synthetic Muse KL panels. No application pass rates are implied.

Run once inside the research image with python panels/make.py. Split-specific
task domains and renderers, 512 scored next tokens per record. Freeze all
outputs before scoring. Use screen for selection and confirm for development
confirmation. Keep fresh sealed until the finalist is fixed.
"""

import hashlib
import json
import random
import tempfile
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = {
    "screen": ["orchard", "railway"],
    "confirm": ["aquarium", "pottery"],
    "fresh": ["museum", "glacier", "observatory", "ferry", "vineyard", "cinema"],
}
CASES = {
    "screen": ["harvest", "wagon"],
    "confirm": ["salinity", "kiln"],
    "fresh": ["exhibit", "moraine", "eclipse", "ticket", "grape", "film"],
}
WORDS = [
    [
        "alba",
        "ivory",
        "pear",
        "cedar",
        "plume",
        "clover",
        "dawn",
        "blush",
        "bell",
        "reed",
        "coral",
        "pearl",
    ],
    [
        "indigo",
        "amber",
        "dusk",
        "tide",
        "chalk",
        "ash",
        "silver",
        "jade",
        "maple",
        "willow",
        "moss",
        "lynx",
    ],
    [
        "cobalt",
        "umber",
        "noon",
        "copper",
        "frost",
        "snow",
        "flint",
        "birch",
        "rose",
        "plum",
        "silk",
        "oak",
    ],
]
LANG = [
    (
        "El registro está incompleto. Comprueba los nombres antes de guardar los cambios.",
        "Encontré dos notas con horas diferentes. Voy a conservar las dos hasta que podamos verificar la fecha.",
        "La primera nota corresponde a la visita del lunes. Guarda la segunda en el archivo de correcciones.",
    ),
    (
        "La fiche contient une erreur de transcription. Quel numéro apparaît sur le bon original ?",
        "Je vois une ligne ajoutée au crayon dans la marge. Il faut vérifier le total avec la personne de garde.",
        "Merci de garder une copie lisible du document et de corriger la quantité dans le registre.",
    ),
    (
        "Die Reihenfolge der Einträge stimmt nicht. Bitte lies zuerst die handschriftlichen Notizen.",
        "Für diesen Termin liegen zwei Bestätigungen vor. Welche davon soll ich dem Bericht beifügen?",
        "Die neuere Fassung enthält die aktualisierte Uhrzeit. Bitte ergänze auch den Namen der zuständigen Person.",
    ),
]
CATEGORIES = ("python", "csharp", "agent", "tools", "math", "multi", "records", "long")


def generate(split, category, index):
    domain = DOMAINS[split][index]
    item = CASES[split][index]
    mode = list(DOMAINS).index(split)
    rng = random.Random(f"{domain}/{category}/v1")
    words = WORDS[mode]
    title = item.title()
    yield f"Working notes for the {domain} team. Section {category}, {item} review.\n"
    for i in range(96):
        a, b, k = rng.randint(24, 143), rng.randint(4, 22), rng.randint(2, 7)
        x, y = rng.sample(words, 2)
        name = f"{x}_{item}_{i}"
        ref = f"{domain[:3].upper()}-{i:03d}-{b}"
        if category == "python":
            yield [
                f"def collect_{name}(rows):\n    seen = set()\n    for row in rows:\n        key = row['{x}']\n        if row['{y}'] >= {b} and key not in seen:\n            seen.add(key)\n            yield key, row['{item}']\n",
                f"def summarize_{name}(events):\n    bins = {{}}\n    for event in events:\n        bucket = event['{y}'] // {k}\n        bins[bucket] = bins.get(bucket, 0) + event.get('{x}', {a})\n    return sorted(bins.items())\n",
                f"def parse_{name}(line: str) -> tuple[str, int]:\n    label, sep, raw = line.strip().partition('{x}:')\n    if not sep:\n        raise ValueError('missing {item} field')\n    value = int(raw)\n    if value > {a}:\n        raise OverflowError(label)\n    return label, value\n",
            ][mode]
        elif category == "csharp":
            yield [
                f"public record {title}{i}(string {x.title()}, decimal {y.title()})\n{{\n    public decimal Fee(decimal rate) => Math.Round(rate * {y.title()} / {b}m, 2);\n    public bool Valid => {x.title()}.Length >= {k};\n}}\n",
                f"[Theory]\n[InlineData({a}, {b}, {a - b})]\n[InlineData({k}, {a}, 0)]\npublic void {title}_{x}_{i}(int stock, int used, int expected)\n{{\n    var actual = Math.Max(0, stock - used);\n    Assert.Equal(expected, actual);\n}}\n",
                f'public static IEnumerable<string> Find{title}{i}(IEnumerable<{title}> entries)\n{{\n    return entries.Where(e => e.Tag != "{x}" && e.Count < {a})\n        .OrderBy(e => e.Date).ThenBy(e => e.Code)\n        .Select(e => e.Code).Take({b});\n}}\n',
            ][mode]
        elif category == "agent":
            yield [
                f"User: Locate {ref} in the {x} list and check whether it can supply {b} units.\nAssistant: I'll look up the latest counts.\nTool: inventory.lookup({name!r})\nResult: available={a}, reserved={k}.\nAssistant: After reservations, {a - k} remain. The requested quantity {'fits' if a - k >= b else 'exceeds available inventory'}.\n",
                f"Operator: Why did the {item} validation report reject {ref}?\nAction: read_file(path='reports/{y}/{name}.log', start={a})\nObservation: expected integer but found '{b}.0' in column {k}.\nPlan: Inspect how the spreadsheet formats this column. Check all fractional values before converting to integers.\n",
                f"Request: Compare the two revisions of {ref} before assigning a reviewer.\nAssistant to archive.diff: left={a}, right={a + k}, key={name}\nArchive: {b} lines inserted in {x}.md, {k} removed from {y}.csv.\nAssistant: The net change is {b - k:+d} lines. Please ask the {domain} steward to review the table as well as the notes.\n",
            ][mode]
        elif category == "tools":
            call = [
                {
                    "name": "schedule_" + item,
                    "arguments": {
                        "slot": ref,
                        "labels": [x, y],
                        "count": b,
                        "urgent": a > 100,
                    },
                },
                {
                    "method": "audit.query",
                    "params": {
                        "filters": {x: {"gte": k}, y: {"lt": a}},
                        "fields": [item, ref],
                        "limit": b,
                    },
                    "id": i,
                },
                {
                    "type": "function_call",
                    "call_id": ref,
                    "function": {
                        "name": "annotate_" + domain,
                        "arguments": json.dumps(
                            {
                                "text": f'{x} "{item}" / {y}',
                                "source": name,
                                "offsets": [b, a],
                            }
                        ),
                    },
                },
            ][mode]
            yield json.dumps(call) + "\n"
        elif category == "math":
            yield [
                f"Batch {ref} has {a} pieces and needs {b} kept aside. How many complete packs of {k} can we ship? First subtract the reserve to get {a - b}. Divide by {k} to obtain {(a - b) // k} complete packs, leaving {(a - b) % k} loose pieces.\n",
                f"At station {x} we have {a} readings averaging {k} and {b} readings averaging {k + 3}. The combined sum is {a * k} + {b * (k + 3)} = {a * k + b * (k + 3)}. The weighted mean over {a + b} values is {(a * k + b * (k + 3)) / (a + b):.3f} rounded to three decimals.\n",
                f"Trip {ref} starts at {k:02d}:{b:02d}. Add {a} minutes of travel plus a stop of {k} minutes. Counting from midnight gives {60 * k + b + a + k} minutes. Quotient and remainder after division by 60 give arrival at {k + (b + a + k) // 60:02d}:{(b + a + k) % 60:02d}.\n",
            ][mode]
        elif category == "multi":
            yield f"{ref} ({x} / {y})\n{LANG[mode][i % 3]}\n"
        elif category == "records":
            yield [
                f"INSERT INTO {item}_lots (tag, source, units, parent) VALUES ('{ref}', '{x}', {a}, '{y}');\n",
                f"[{domain}.{name}]\npath = 'notes/{ref}.txt'\npriority = {k}\nthresholds = [{b}, {a}]\n",
                f'<{item} id="{ref}" weight="{a}"><label>{x}</label><link rel="{y}" rank="{k}" /></{item}>\n',
            ][mode]
        else:
            yield [
                f"Log {ref}. The {x} crew moved {a} units to {y} and marked {b} for inspection. Supervisor {name} signed the transfer at {k}:15.\n",
                f"{ref} | {name} | {y} | adjustment {a - b} | margin {k}% | review date 2025-{k:02d}-{b:02d}\n",
                f"Field note {ref}: At the {x} entrance, {a} visitors selected the route through {y}. Of those, {b} returned for a second visit within {k} days.\n",
            ][mode]


def crop(tokenizer, prompt, target):
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    if len(ids) < target:
        raise ValueError("short record")
    for size in range(target, target + 64):
        part = ids[:size]
        text = tokenizer.decode(part, skip_special_tokens=False)
        if (
            len(part) == size
            and tokenizer.encode(text, add_special_tokens=False).ids == part
        ):
            return text, part
    raise ValueError("unstable token boundary")


def main():
    tokenizer = Tokenizer.from_file(str(ROOT / "checkpoints/INT4/tokenizer.json"))
    seen = set()
    for split, domains in DOMAINS.items():
        records, stream = [], []
        for category in CATEGORIES:
            for index in range(len(domains)):
                target = 2049 if category == "long" else 513
                prompt, ids = crop(
                    tokenizer, "".join(generate(split, category, index)), target
                )
                key = tuple(ids[-512:])
                if key in seen:
                    raise ValueError("duplicate evaluation suffix")
                seen.add(key)
                records.append(
                    {
                        "prompt": prompt,
                        "source": f"{category}/{domains[index]}",
                        "score_from": len(ids) - 513,
                    }
                )
                stream.extend(ids)
        payload = "".join(
            json.dumps(row, ensure_ascii=False) + "\n" for row in records
        ).encode()
        raw = np.asarray(stream, dtype="<i4").tobytes()
        out = ROOT / "evaluation" / split
        with tempfile.TemporaryDirectory(dir=out.parent) as stage:
            path = Path(stage)
            for name, data in [("kld.jsonl", payload), ("expected.i32", raw)]:
                if out.exists():
                    if (out / name).read_bytes() != data:
                        raise ValueError("frozen panel changed")
                else:
                    (path / name).write_bytes(data)
            if not out.exists():
                path.rename(out)
        print(split, len(records) * 512, hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
