"""Run from the directory containing tokenizer.json and NVIDIA/RULER@db43f92 in ruler/."""

import runpy
import sys
import types
from pathlib import Path

from tokenizers import Tokenizer

root = Path("ruler/scripts/data/synthetic").resolve()
sys.path.insert(0, str(root))
from constants import TASKS

tok = Tokenizer.from_file("tokenizer.json")
adapter = types.ModuleType("tokenizer")
adapter.select_tokenizer = lambda *_: types.SimpleNamespace(
    text_to_tokens=lambda s: tok.encode(s, add_special_tokens=False).ids
)
sys.modules["tokenizer"] = adapter
for length in (128, 256, 512, 1024):
    for task in ["niah"]:
        opts = (
            "--type_haystack needle --type_needle_k uuids --type_needle_v uuids --num_needle_k 8 --num_needle_q 8 --num_needle_v 1"
            if task == "niah"
            else "--type_haystack noise --num_chains 1 --num_hops 4"
        )
        template = (
            "<|start|>user<|message|>"
            + TASKS[task]["template"]
            + "<|eot|><|start|>assistant to=user<|message|>"
            + TASKS[task]["answer_prefix"]
        )
        sys.argv = [
            str(root / (task + ".py")),
            "--max_seq_length",
            str(length * 1024),
            "--num_samples",
            "1",
            "--tokens_to_generate",
            "512",
            "--tokenizer_path",
            "tokenizer.json",
            "--random_seed",
            "7925",
            "--save_dir",
            "deepdata",
            "--save_name",
            task + str(length),
            "--template",
            template,
            *opts.split(),
        ]
        runpy.run_path(sys.argv[0], run_name="__main__")
