"""Run the guarded serial and paged families through a bounded decoder span."""

import argparse
from hashlib import sha256
from pathlib import Path

from stage_qwen38_holdout_recurrent import replace
from stage_qwen38_later_attention import HOOK

SOURCES = {
    "control": "6967abc17b46e40b909bd6f26c12f5f208d21594c719d78581e825fa9e6bbc2f",
    "mtp": "f23db988d39855d62431548b8683814729c2db4e062457448dc63006a54e486f",
    "gdn": "0197ec258a0d919a0bb86398d1fe86886ed0d04f7b108a6ceb7704915d653cdb",
}
ATTENTION = {15: "fifteen", 19: "nineteen", 23: "twenty_three",
             27: "twenty_seven", 31: "thirty_one"}
EARLIER = (0, 1, 2, 4, 5, 6, 8, 9, 10)
SWEEP = tuple(layer for layer in range(12, 31) if layer % 4 != 3)

APPLY = '''
                    if torch.distributed.get_world_size() != 2 or tuple(sorted(sweep_rows)) != (13, 14):
                        raise ValueError("later attention sweep lost the TP2 packet")
                    if not torch.equal(replacement[1:], output[1:]):
                        raise ValueError("historical attention changed a later row before the sweep")
                    historical = digest(replacement[0])
                    peer = digest(output[3])
                    votes = []
                    for pos in (13, 14):
                        name = f"sweep-layer{SWEEP_LAYER}-p{pos}-rank{rank}.json"
                        path = Path("/ie026-serial") / name
                        if not 0 < path.stat().st_size <= 8192:
                            raise ValueError("invalid serial sweep receipt size")
                        target = json.loads(path.read_bytes())
                        if (target["rank"], target["position"], target["packet"]) != (rank, pos, [pos]):
                            raise ValueError("wrong serial sweep receipt owner")
                        serial, grouped = target["stages"], sweep_rows[pos]
                        a, b = serial["core"], grouped["core"]
                        row = packet.index(pos)
                        shadow_digest = fingerprints(result.reshape_as(output), [row])
                        b["paged_shadow"] = shadow_digest
                        b["candidate_checks"] = {
                            "serial_qkv_exact": serial["qkv"] == grouped["qkv"],
                            "serial_query_exact": a["inputs"][0] == b["inputs"][0],
                            "serial_cache_exact": a["logical_cache"] == b["logical_cache"],
                            "serial_paged_exact": a["output"] == shadow_digest,
                        }
                        votes.append(sweep_open[pos] and all(b["candidate_checks"].values()))
                    vote = torch.tensor(votes, dtype=torch.int32, device=output.device)
                    torch.distributed.all_reduce(vote, op=torch.distributed.ReduceOp.MIN)
                    for pos, admitted in zip((13, 14), vote.tolist(), strict=True):
                        sweep_open[pos] = bool(admitted)
                        row = packet.index(pos)
                        if admitted:
                            replacement[row].copy_(result.reshape_as(output)[row])
                        sweep_rows[pos]["core"]["applied"] = bool(admitted)
                    if (digest(replacement[0]) != historical or digest(replacement[3]) != peer
                            or any(not sweep_open[pos] and not torch.equal(replacement[packet.index(pos)],
                                                                          output[packet.index(pos)])
                                   for pos in (13, 14))):
                        raise ValueError("attention sweep modified an unowned output")
'''


def gdn_layers_for(frontier_end):
    if frontier_end not in (31, 32, 34, 63):
        raise ValueError("unsupported GDN frontier")
    return (*SWEEP, *(layer for layer in range(32, frontier_end + 1) if layer % 4 != 3))


def attention_layers_for(frontier_end):
    return (*ATTENTION, *range(35, frontier_end + 1, 4))


def stage_tail_attention(source, layers):
    template = "observe_layer_thirty_one_attention"
    start = source.index(f"\ndef {template}(")
    stop = source.index("\nHOLDOUT_PAGED_LAYER31_REFS", start)
    helper = source[start:stop]
    begin = helper.index('                    stages[site]["cache"] = dict(')
    end = helper.index('                    return replacement', begin)
    helper = helper[:begin] + "                    replacement = output.clone()\n" + helper[end:]
    call = f"""                {template}(runner, stack, [pos for _, pos in targets],
                                            'mtp', torch.distributed.get_rank(), Path("/ie026-capture"), sweep31_stages, sweep_open)"""
    extra_calls = []
    helpers = []
    for layer in layers:
        name = f"observe_sweep_layer_{layer}_attention"
        extra = (helper.replace(template, name)
                 .replace("int(match[1]) == 31", f"int(match[1]) == {layer}")
                 .replace("attention12-layer31", f"attention12-layer{layer}"))
        anchor = '                    return replacement\n                if site == "output":'
        extra = replace(extra, anchor, APPLY.replace("SWEEP_LAYER", str(layer)) + anchor)
        helpers.append(extra)
        extra_calls.append(call.replace(template, name).replace("sweep31_stages", f"sweep{layer}_stages"))
    source = source[:start] + "".join(helpers) + source[start:]
    return replace(source, call, "\n".join((call, *extra_calls)))



def stage(raw, role, *, frontier_end=31):
    if sha256(raw).hexdigest() != SOURCES[role]:
        raise ValueError("verified attention-family source drift")
    source = raw.decode()
    gdn_layers = gdn_layers_for(frontier_end)
    if role == "gdn":
        anchor = 'frame["layer"] in (12, 13, 14) and frame["positions"] == [13]'
        if source.count(anchor) != 2:
            raise ValueError("serial state entry and exit scopes changed")
        source = source.replace(anchor, f'frame["layer"] in {gdn_layers!r} and frame["positions"] in ([13], [14])')
        anchor = f'frame is not None and frame["layer"] in {EARLIER + (12, 13, 14)!r} and frame["positions"] == [12, 13, 14, 15]'
        source = replace(source, anchor, anchor.replace(repr(EARLIER + (12, 13, 14)), repr(EARLIER + gdn_layers)))
    else:
        shared = "            sweep_open = {13: True, 14: True}\n"
        for layer in attention_layers_for(frontier_end):
            shared += (HOOK.replace("later_", f"sweep{layer}_")
                       .replace("modules[3]", f"modules[{layer}]")
                       .replace("later-attention-p", f"sweep-layer{layer}-p"))
        anchor = "        with ExitStack() as stack:\n"
        source = replace(source, anchor, anchor + shared)
        if role == "control":
            anchor = f'{EARLIER + (12, 13, 14)!r} if step == 2 else ({EARLIER!r} if step == 3 else (0,))'
            source = replace(source, anchor, f'{EARLIER + gdn_layers!r} if step in (2, 3) else (0,)')
        else:
            for layer, label in ATTENTION.items():
                function = f"observe_layer_{label}_attention"
                start = source.index(f"\ndef {function}(")
                stop = source.index("\nHOLDOUT_PAGED_LAYER", start)
                helper = source[start:stop]
                signature = helper.splitlines()[1]
                helper = replace(helper, signature, signature[:-2] + ", sweep_rows, sweep_open):")
                anchor = '                    return replacement\n                if site == "output":'
                helper = replace(helper, anchor, APPLY.replace("SWEEP_LAYER", str(layer)) + anchor)
                source = source[:start] + helper + source[stop:]
                args = ', attention15_stages[13]' if layer == 15 else ''
                call = f'''                {function}(runner, stack, [pos for _, pos in targets],
                                            'mtp', torch.distributed.get_rank(), Path("/ie026-capture"){args})'''
                source = replace(source, call, call[:-1] + f", sweep{layer}_stages, sweep_open)")
            if frontier_end == 63:
                source = stage_tail_attention(source, range(35, 64, 4))
    compile(source, "<Qwen3.8 bounded operation-family sweep>", "exec")
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("role", choices=SOURCES)
    frontier = parser.add_mutually_exclusive_group()
    frontier.add_argument("--include-frontier", dest="frontier_end", action="store_const", const=32)
    frontier.add_argument("--frontier-end", type=int, choices=(31, 32, 34, 63))
    parser.set_defaults(frontier_end=31)
    args = parser.parse_args()
    print(stage(args.source.read_bytes(), args.role, frontier_end=args.frontier_end), end="")
