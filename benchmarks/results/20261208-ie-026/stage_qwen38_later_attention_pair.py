"""Apply the authenticated later layer-seven row and observe layer eleven."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from stage_qwen38_holdout_recurrent import replace
from stage_qwen38_later_attention import HOOK

SOURCES = {
    "control": "3db6f420607bf5f6a2c77a45dcfb5b897d075abdd2fe04179c08258745dd1f80",
    "mtp": "503305ed4aa103240049178e3ed5f0025e024ed5baddbdf0ff656ff1b05888bc",
}


NEXT_SOURCES = {
    "control": "d3e64ec4e3ac42b65b7d0399a7e84acefbc018960ee5d86c2eba530fe5975a97",
    "mtp": "47b9984ae0615b4c4edc4664a306822f496f974a17aa4ac2090fbf324d3bfb49",
}


def apply_contract(root, layer=7):
    results = {}
    for rank in (0, 1):
        name = f"later-layer{layer}-p14-rank{rank}.json"
        left, right = [json.loads((root / "capture" / mode / name).read_bytes())
                       for mode in ("control", "mtp")]
        if (left["rank"], left["position"], left["packet"],
                right["rank"], right["position"], right["packet"]) != (rank, 14, [14], rank, 14, [12, 13, 14, 15]):
            raise ValueError("unrecognized later attention source row")
        a, b = left["stages"], right["stages"]
        if (a["qkv"] != b["qkv"] or a["core"]["logical_cache"] != b["core"]["logical_cache"]
                or a["core"]["inputs"][0] != b["core"]["inputs"][0]
                or a["core"]["output"] != b["core"]["paged_shadow"]
                or a["core"]["output"] == b["core"]["output"]):
            raise ValueError("unverified later attention substitution")
        results[rank] = {key: b[key] for key in ("qkv", "core")}
    return results


def stage(raw, role, reference):
    if sha256(raw).hexdigest() != SOURCES[role]:
        raise ValueError("third GDN observer source drift")
    source = raw.decode()
    hook = (HOOK.replace("later_", "attention11_").replace("modules[3]", "modules[11]")
            .replace("([13], [14], [12, 13, 14, 15])", "([13], [12, 13, 14, 15])")
            .replace("if pos in (13, 14)", "if pos == 13")
            .replace("later-attention-p", "later-layer11-p"))
    anchor = "        with ExitStack() as stack:\n"
    source = replace(source, anchor, anchor + hook)
    if role == "mtp":
        start = source.index("\ndef observe_successor_attention(")
        stop = source.index("\ndef observe_layer_eleven_attention(", start)
        anchor = '                    return replacement\n                if site == "output":'
        layer7 = replace(source[start:stop], anchor, '''                    expected_later = VERIFIED_LAYER7_ROW14[rank]
                    if later_shadow != expected_later:
                        raise ValueError("row-14 layer-seven replay missed its verified operands")
                    prior_rows = digest(replacement[:2])
                    fourth = digest(output[3])
                    replacement[2].copy_(result.reshape_as(output)[2])
                    if digest(replacement[:2]) != prior_rows or digest(replacement[3]) != fourth:
                        raise ValueError("row-14 replay changed unowned attention rows")
                    later_shadow["core"]["applied"] = {
                        "output": fingerprints(replacement, [2]), "unowned_rows_exact": True,
                    }
                    return replacement
                if site == "output":''').replace("VERIFIED_LAYER7_ROW14[rank]", repr(reference) + "[rank]", 1)
        source = source[:start] + layer7 + source[stop:]
        start = source.index("\ndef observe_layer_eleven_attention(")
        stop = source.index("\ndef observe_layer_fifteen_attention(", start)
        anchor = '                    stages[site]["paged"] = fingerprints(result.reshape_as(output), [0])'
        layer11 = replace(source[start:stop], "rank, folder):", "rank, folder, shadow):")
        layer11 = replace(layer11, anchor, anchor + '''
                    shadow["core"]["paged_shadow"] = fingerprints(result.reshape_as(output), [1])
''')
        source = source[:start] + layer11 + source[stop:]
        call = '''                observe_layer_eleven_attention(runner, stack, [pos for _, pos in targets],
                                            'mtp', torch.distributed.get_rank(), Path("/ie026-capture"))'''
        source = replace(source, call, call[:-1] + ", attention11_stages[13])")
    compile(source, "<Qwen3.8 later attention pair>", "exec")
    return source

def stage_next(raw, role, reference):
    if sha256(raw).hexdigest() != NEXT_SOURCES[role]:
        raise ValueError("fourth GDN observer source drift")
    source = raw.decode()
    hook = (HOOK.replace("later_", "attention15_").replace("modules[3]", "modules[15]")
            .replace("([13], [14], [12, 13, 14, 15])", "([13], [12, 13, 14, 15])")
            .replace("if pos in (13, 14)", "if pos == 13")
            .replace("later-attention-p", "later-layer15-p"))
    anchor = "        with ExitStack() as stack:\n"
    source = replace(source, anchor, anchor + hook)
    if role == "mtp":
        start = source.index("\ndef observe_layer_eleven_attention(")
        stop = source.index("\ndef observe_layer_fifteen_attention(", start)
        anchor = '                    return replacement\n                if site == "output":'
        layer11 = replace(source[start:stop], anchor, '''                    if later_shadow != VERIFIED_LAYER11_ROW14[rank]:
                        raise ValueError("row-14 layer-eleven replay missed its verified operands")
                    prior_rows = digest(replacement[:2])
                    fourth = digest(output[3])
                    replacement[2].copy_(result.reshape_as(output)[2])
                    if digest(replacement[:2]) != prior_rows or digest(replacement[3]) != fourth:
                        raise ValueError("row-14 replay changed unowned attention rows")
                    later_shadow["core"]["applied"] = {
                        "output": fingerprints(replacement, [2]), "unowned_rows_exact": True,
                    }
                    return replacement
                if site == "output":''').replace("VERIFIED_LAYER11_ROW14[rank]", repr(reference) + "[rank]", 1)
        source = source[:start] + layer11 + source[stop:]
        start = source.index("\ndef observe_layer_fifteen_attention(")
        stop = source.index("\ndef observe_layer_nineteen_attention(", start)
        anchor = '                    stages[site]["paged"] = fingerprints(result.reshape_as(output), [0])'
        layer15 = replace(source[start:stop], "rank, folder):", "rank, folder, shadow):")
        layer15 = replace(layer15, anchor, anchor + '''
                    shadow["core"]["paged_shadow"] = fingerprints(result.reshape_as(output), [1])
''')
        source = source[:start] + layer15 + source[stop:]
        call = '''                observe_layer_fifteen_attention(runner, stack, [pos for _, pos in targets],
                                            'mtp', torch.distributed.get_rank(), Path("/ie026-capture"))'''
        source = replace(source, call, call[:-1] + ", attention15_stages[13])")
    compile(source, "<Qwen3.8 next later attention pair>", "exec")
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("role", choices=SOURCES)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--next", action="store_true")
    args = parser.parse_args()
    transform = stage_next if args.next else stage
    print(transform(args.source.read_bytes(), args.role, apply_contract(args.reference, 11 if args.next else 7)), end="")
