"""Apply the verified paged layer-three output to exactly two later rows."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from stage_qwen38_holdout_recurrent import replace

SOURCE = "a4d9d825718c65e11567473a293b12ff3e1ac3564111b46722bb87cb7abb8b05"


def contract(frozen):
    rows = {}
    for rank in (0, 1):
        rows[rank] = {}
        for pos in (13, 14):
            name = f"later-attention-p{pos}-rank{rank}.json"
            control, mtp = [json.loads((frozen / "capture" / mode / name).read_bytes())
                            for mode in ("control", "mtp")]
            if (any(record["rank"] != rank or record["position"] != pos
                    for record in (control, mtp))
                    or control["packet"] != [pos] or mtp["packet"] != [12, 13, 14, 15]):
                raise ValueError("invalid later attention reference ownership")
            target, verifier = [record["stages"] for record in (control, mtp)]
            a, b = target["core"], verifier["core"]
            if (target["qkv"] != verifier["qkv"] or a["inputs"][0] != b["inputs"][0]
                    or a["logical_cache"] != b["logical_cache"]
                    or a["output"] == b["output"] or a["output"] != b["paged_shadow"]):
                raise ValueError("unproven later attention replacement")
            rows[rank][pos] = {key: verifier[key] for key in ("qkv", "core")}
    return rows


def stage(raw, reference):
    if sha256(raw).hexdigest() != SOURCE:
        raise ValueError("later attention observer source drift")
    source = raw.decode()
    anchor = '                                return replacement\n                            if site == "output":'
    source = replace(source, anchor, '''                                if tuple(later_rows) != (13, 14):
                                    raise ValueError("later paged rows changed")
                                expected = LATER_PAGED_ROWS[rank]
                                if later_stages != expected:
                                    raise ValueError("verified later paged operands or oracle changed")
                                focal_digest = digest(replacement[0])
                                untouched_digest = digest(output[3])
                                replacement[1:3].copy_(result.reshape_as(output)[1:3])
                                if digest(replacement[0]) != focal_digest or digest(replacement[3]) != untouched_digest:
                                    raise ValueError("later paged replay changed an unowned row")
                                for pos in later_rows:
                                    later_stages[pos]["core"]["applied"] = {
                                        "output": fingerprints(replacement, [packet.index(pos)]),
                                        "focal_preserved": True,
                                        "fourth_row_preserved": True,
                                    }
                                return replacement
                            if site == "output":''')
    source = source.replace("LATER_PAGED_ROWS[rank]", repr(reference) + "[rank]", 1)
    compile(source, "<Qwen3.8 guarded later paged apply>", "exec")
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("frozen", type=Path)
    args = parser.parse_args()
    print(stage(args.source.read_bytes(), contract(args.frozen)), end="")
