"""Run the packaged stock TP1 portability control with no candidate manifests."""
import json
from pathlib import Path
import sys

from check_qwen4_packaged_natural import TASKS, completion, digest, stream


def main(root):
    result = {}
    serial = 700
    for name, (prompt, _) in TASKS.items():
        arms = {}
        for temperature in (0, 0.6):
            serial += 2
            a, b = (completion(prompt, "stock", i, temperature)
                    for i in (serial - 1, serial))
            exact = {field: a[field] == b[field] for field in ("ids", "text", "scores")}
            if not all(exact.values()):
                raise ValueError("TP1 stock failed within-configuration repeatability")
            arms[str(temperature)] = {
                "prompt_tokens": a["prompt_tokens"], "exact": exact,
                "ids_sha256": digest(a["ids"]), "text_sha256": digest(a["text"]),
            }
        serial += 1
        result[name] = {"repeat_controls": arms, "stream": stream(prompt, "stock", serial)}
    with (root/"tp1-packaged-stock.json").open("x") as out:
        json.dump(dict(tp=1, image=(root/"target/image-id.txt").read_text().strip(),
                       certified_prefill=False, canonical_qsa=False, cases=result), out,
                  indent=2, allow_nan=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
