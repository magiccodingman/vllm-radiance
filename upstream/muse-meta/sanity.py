"""Small deterministic semantic smoke panel, blind to speed results."""

import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

t = Tokenizer.from_file(sys.argv[1])
p = json.loads((Path(__file__).parent / "prefix.json").read_text())
a, b = t.decode(p[:171], skip_special_tokens=False).split(
    "Write a C# function to validate a balanced sequence of parentheses. Include tests."
)
cases = [
    ("What is 17 times 13?", "221"),
    ("Reverse the string trial.", "lairt"),
    ("What is the output of C# Console.Write(17 / 5); ?", "3"),
    ("Which is greater, 9.8 or 9.11?", "9.8"),
    ("How many elements does the JSON array [1,2,[3,4]] contain?", "3"),
    ('Return the value of key \'id\' in {"id":42,"x":0}.', "42"),
    ("What is 2 to the 12th power?", "4096"),
    ("Write the chemical symbol for gold.", "Au"),
]
print(
    json.dumps(
        [
            dict(
                question=q,
                prompt=t.encode(
                    a
                    + q
                    + " Reply with only the answer, without punctuation or explanation."
                    + b,
                    add_special_tokens=False,
                ).ids,
                expected=y,
                answer=t.encode(y, add_special_tokens=False).ids,
            )
            for q, y in cases
        ],
        indent=2,
    )
)
