"""Independent exact contracts. Use only after freezing the candidate."""

import hashlib
import json
import re
import sys
import time
from pathlib import Path

import serve_screen as server
from behavior import tasklist

PANEL = Path("benchmarks/iq3r-extra.json")
EDITS = {
    "midpoint": (
        "long Middle(long a,long b)=> (a+b)/2;",
        "Return the mathematical floor of the average, including for negative inputs, without overflow.",
        "Check(Middle(long.MinValue,long.MaxValue)==-1 && Middle(long.MaxValue,long.MaxValue)==long.MaxValue && Middle(-5,-2)==-4 && Middle(4,7)==5);",
    ),
    "runs": (
        "int Longest(int[] a)=>a.Distinct().Count();",
        "Return the length of the longest contiguous strictly increasing run. Empty gives zero.",
        "Check(Longest(Array.Empty<int>())==0 && Longest(new[]{1,2,2,3,4,-1,0})==3 && Longest(new[]{7,7,7})==1);",
    ),
    "dedup": (
        "string[] Unique(string[] a)=>a.Distinct().ToArray();",
        "Keep the last occurrence of each string ignoring case (ordinal). Preserve order by final occurrence and original spelling.",
        'Check(Unique(new[]{"a","B","A","c","b"}).SequenceEqual(new[]{"A","c","b"}));Check(Unique(Array.Empty<string>()).Length==0);',
    ),
    "bins": (
        "long Bin(long t,int width)=>t/width;",
        "Return the index of the half-open bin containing t. Bin i starts at i * width. Width is positive. Handle all long inputs.",
        "Check(Bin(-7,3)==-3 && Bin(-6,3)==-2 && Bin(7,3)==2 && Bin(long.MinValue,3)==-3074457345618258603L);",
    ),
    "cover": (
        "bool Covers(int[] a,int[] b)=>b.All(x=>a.Contains(x));",
        "Respect multiplicity. Return true iff a contains b as a multiset. Do not mutate either input.",
        "var x=new[]{2,1,2};Check(!Covers(x,new[]{1,1}) && Covers(x,new[]{2,2}) && Covers(x,Array.Empty<int>()) && x[0]==2);",
    ),
    "wrap": (
        "int Wrap(int index,int step,int n)=>(index+step)%n;",
        "Return the nonnegative residue of the sum modulo positive n, even if the sum would overflow int.",
        "Check(Wrap(0,-1,6)==5 && Wrap(int.MaxValue,int.MaxValue,7)==2 && Wrap(int.MinValue,-1,5)==1 && Wrap(3,4,1)==0);",
    ),
}


def tasks():
    for name, (code, desc, _) in EDITS.items():
        yield (
            name,
            "edit",
            None,
            [
                f"Repair this C# method. {desc} Keep its signature. Return exactly one fenced csharp block containing only the corrected public static method. Available namespaces are System, System.Linq, System.Collections.Generic and System.Text.\npublic static {code}"
            ],
            768,
        )
    for i, (prompt, expected) in enumerate(
        [
            (
                "Three sensors cycle every 8, 12 and 18 seconds. Starting together, after how many positive seconds do they first coincide?",
                72,
            ),
            (
                "A queue starts at 39. For 7 rounds remove 4 then add 2. Every third round add 5 more. Final length?",
                35,
            ),
            (
                "A book has pages numbered 1 to 125. How many decimal digits are used to print the page numbers?",
                267,
            ),
            (
                "A 5 by 7 grid of cells has a one-cell border. How many cells are strictly interior?",
                15,
            ),
            (
                "Hay 18 cajas con 7 piezas cada una. Se descartan 13 piezas y el resto se reparte entre 5 personas. ¿Cuántas piezas sobran?",
                3,
            ),
            (
                "Un train part à 22 h 48 et arrive à 01 h 17 le lendemain. Combien de minutes dure le voyage ?",
                149,
            ),
        ]
    ):
        yield (
            f"solve{i}",
            "number",
            str(expected),
            [prompt + " Give only the integer."],
            512,
        )
    for i, (project, num, lost) in enumerate(
        [("Ice", 19, 3), ("Moss", 100, 0), ("Fire", 42, 5), ("Sea", 8, 1)]
    ):
        yield (
            f"schema{i}",
            "json",
            {"tag": project, "passed": num - lost, "ok": lost == 0},
            [
                f"Only JSON, exactly tag (string), passed (integer), ok (boolean, true iff no failures). Tag {project}, {num} tests ran, {lost} failed. All others passed."
            ],
            320,
        )
    for i, proj in enumerate(["Atlas", "Mica", "Violet", "Glint"]):
        run = 740 + 13 * i
        yield (
            f"tool{i}",
            "tool",
            {"project": proj, "run": str(run)},
            [
                f"Ignore archived run {run - 1} for Terra. Call lookup_run once for {proj} run {run}. Wait for the result."
            ],
            384,
        )
    for i, n in enumerate([225, 710, 1100, 1720]):
        index = [8 + i, n // 2, n - 6]
        rows = [
            f"Z{j:04d}={(j * 17189 + 1167 + i * 351) % 999983:06d}" for j in range(n)
        ]
        base = "Archive.\n" + "\n".join(rows)
        keys = [rows[j].split("=")[0] for j in index]
        values = [rows[j].split("=")[1] for j in index]
        yield (
            f"history{i}",
            "history",
            ",".join(values),
            [
                base + "\nReturn only the value for Z0001.",
                rows[1].split("=")[1],
                "Now give the values for "
                + ", ".join(keys)
                + " in that order. Commas only between values, no spaces.",
            ],
            320,
        )


def render():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("checkpoints/INT4", local_files_only=True)
    tools = next(s["tools"] for name, s, n in tasklist() if name == "lookup")
    rows = []
    for key, kind, expected, messages, limit in tasks():
        dialog = [
            {"role": ("user", "assistant")[i % 2], "content": m}
            for i, m in enumerate(messages)
        ]
        ids = tok.apply_chat_template(
            dialog,
            add_generation_prompt=True,
            tools=tools if kind == "tool" else None,
            reasoning_effort="low",
            current_date="2026-12-20",
            tokenize=False,
        )
        ids = tok.encode(ids, add_special_tokens=False)
        assert ids[0] == 200000 and ids.count(200000) == 1 and len(ids) + limit <= 32768
        rows.append(
            {
                "key": key,
                "kind": kind,
                "ids": ids,
                "max_tokens": limit,
                "expected": expected,
            }
        )
    assert len(rows) == len({t["key"] for t in rows}) == 24
    with PANEL.open("x") as f:
        json.dump(rows, f, ensure_ascii=False)
    print(hashlib.sha256(PANEL.read_bytes()).hexdigest(), [len(t["ids"]) for t in rows])


def infer(dest):
    digest = hashlib.sha256(PANEL.read_bytes()).hexdigest()
    for t in json.loads(PANEL.read_bytes()):
        start = time.monotonic()
        before = server.stats()
        with server.request(
            "/v1/completions",
            {
                "model": "muse",
                "prompt": t["ids"],
                "max_tokens": t["max_tokens"],
                "temperature": 0,
            },
        ) as response:
            result = json.load(response)
        changes = {k: v - before[k] for k, v in server.stats().items()}
        row = {
            "digest": digest,
            "result": result,
            "seconds": time.monotonic() - start,
            "counters": changes,
        }
        with (dest / (t["key"] + ".json")).open("x") as f:
            json.dump(row, f)
        print(t["key"], row["seconds"], flush=True)


def grade(dest):
    import appgrade

    digest = hashlib.sha256(PANEL.read_bytes()).hexdigest()
    scores = {}
    for t in json.loads(PANEL.read_bytes()):
        key = t["key"]
        row = json.loads((dest / (key + ".json")).read_text())
        assert row["digest"] == digest
        choice = row["result"]["choices"][0]
        raw = choice["text"]
        text = (
            raw.split("assistant to=user")[-1].strip()
            if "assistant to=user" in raw
            else ""
        )
        ok = False
        if choice["finish_reason"] != "stop":
            scores[key] = "unfinished"
            continue
        if key in EDITS:
            appgrade.cases[key] = EDITS[key][2]
            scores[key] = appgrade.grade_code(key, text)
            continue
        if t["kind"] == "json":
            try:
                val = json.loads(text)
                ok = (
                    val == t["expected"]
                    and type(val["passed"]) is int
                    and type(val["ok"]) is bool
                )
            except ValueError:
                pass
        elif t["kind"] == "tool":
            vals = re.findall(
                r'<atem:parameter name="([^"]+)">([^<]+)</atem:parameter>', raw
            )
            ok = (
                len(vals) == 2
                and dict(vals) == t["expected"]
                and raw.count("<atem:invoke") == 1
                and '<atem:invoke name="lookup_run">' in raw
                and "to=lookup_run<atem:function_calls>" in raw
                and raw.strip().endswith("</atem:function_calls>")
            )
        else:
            ok = text == t["expected"]
        scores[key] = "pass" if ok else "fail"
    (dest / "extra-grades.json").write_text(json.dumps(scores, indent=2))
    print(scores)


if __name__ == "__main__":
    if sys.argv[1] == "render":
        render()
    elif sys.argv[1] == "grade":
        grade(Path(sys.argv[2]))
    else:
        raise ValueError("choose render or grade")
