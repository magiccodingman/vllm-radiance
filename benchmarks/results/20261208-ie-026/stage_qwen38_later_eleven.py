"""Apply the verified layer-eleven row and extend serial GDN to its peer."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from stage_qwen38_holdout_recurrent import replace

SOURCES = {
    "control": "e36c64ca612649226b591440ddd037a13f1356d969a8d02607ec9c2815d47709",
    "mtp": "180de48287ce6d8134dffeba878adc856c5ac4ed89e83e1c46df6004ed84effb",
    "gdn": "a21f236f4e7afb9a5e9ca0320053f1ebee21a55a1c4a66cae3cb9302f6f4fc0e",
}


def contract(root):
    result = {}
    for rank in (0, 1):
        name = f"later-layer11-p13-rank{rank}.json"
        left, right = [json.loads((root / "capture" / role / name).read_bytes())
                       for role in ("control", "mtp")]
        if (left["rank"], left["position"], left["packet"],
                right["rank"], right["position"], right["packet"]) != (rank, 13, [13], rank, 13, [12, 13, 14, 15]):
            raise ValueError("unexpected layer-eleven packet owner")
        a, b = left["stages"], right["stages"]
        if (a["qkv"] != b["qkv"] or a["core"]["inputs"][0] != b["core"]["inputs"][0]
                or a["core"]["logical_cache"] != b["core"]["logical_cache"]
                or a["core"]["output"] != b["core"]["paged_shadow"]
                or a["core"]["output"] == b["core"]["output"]):
            raise ValueError("layer-eleven paged output was not verified")
        result[rank] = {key: b[key] for key in ("qkv", "core")}
    return result


def stage(raw, role, reference):
    if sha256(raw).hexdigest() != SOURCES[role]:
        raise ValueError("later attention source drift")
    source = raw.decode()
    if role == "control":
        source = replace(source,
                         "((0, 1, 2, 4, 5, 6, 8, 9, 10) if step == 2 else ((0, 1, 2, 4, 5, 6) if step == 3 else (0,)))",
                         "((0, 1, 2, 4, 5, 6, 8, 9, 10) if step in (2, 3) else (0,))")
    elif role == "gdn":
        anchor = 'frame["layer"] in (8, 9, 10) and frame["positions"] == [13]'
        if source.count(anchor) != 2:
            raise ValueError("third GDN entry and exit scopes drifted")
        source = source.replace(anchor, anchor.replace('== [13]', 'in ([13], [14])'))
    else:
        start = source.index("\ndef observe_layer_eleven_attention(")
        stop = source.index("\ndef observe_layer_fifteen_attention(", start)
        anchor = '                    return replacement\n                if site == "output":'
        helper = replace(source[start:stop], anchor, '''                    if shadow != VERIFIED_LAYER11_ROW13[rank]:
                        raise ValueError("later layer-eleven inputs or paged output changed")
                    focal = digest(replacement[0])
                    peers = digest(output[2:])
                    replacement[1].copy_(result.reshape_as(output)[1])
                    if digest(replacement[0]) != focal or digest(replacement[2:]) != peers:
                        raise ValueError("layer-eleven replay changed an unowned row")
                    shadow["core"]["applied"] = {
                        "output": fingerprints(replacement, [1]), "unowned_rows_exact": True,
                    }
                    return replacement
                if site == "output":''')
        source = source[:start] + helper.replace("VERIFIED_LAYER11_ROW13[rank]", repr(reference) + "[rank]", 1) + source[stop:]
    compile(source, "<Qwen3.8 later layer-eleven cohort>", "exec")
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("role", choices=SOURCES)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    print(stage(args.source.read_bytes(), args.role, contract(args.reference)), end="")
