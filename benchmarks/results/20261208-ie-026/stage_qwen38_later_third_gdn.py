"""Extend the serial GDN route through the third block and observe row 14 attention."""

import argparse
from hashlib import sha256
from pathlib import Path

from stage_qwen38_holdout_recurrent import replace

SOURCES = {
    "control": "7e35e2145343e1acaf1d49ed247cfdc7d6191d7d9c9a43c5c647338f000f9fd0",
    "mtp": "99163b2537a4d14d22892f63df2164b4acb26c0ce5e339c3dc4d5c644fad95ba",
    "gdn": "70dfd56e770567cd11a4a21ca24046763888ab3b3644d9b2ccbfcc544c98e684",
}
EARLIER = (0, 1, 2, 4, 5, 6)
THIRD = (8, 9, 10)
FOURTH = (12, 13, 14)
FOURTH_SOURCES = {
    "control": "5ebdb0669a64099745e0bdde13eaef5b8c8c570d3793f6d607deb6adbcfaf10b",
    "mtp": "c347727f7f99b5f6b63de3a3930a441568cc33241938abf23d4067884f19ef73",
    "gdn": "9005077edd0182e090fe002abeeeacd516a676a1ab39c4457fbf14170894bb74",
}


def stage(raw, role):
    if sha256(raw).hexdigest() != SOURCES[role]:
        raise ValueError("verified later Qwen3.8 source drift")
    source = raw.decode()
    if role == "gdn":
        scope = f'frame["layer"] in {EARLIER!r} and frame["positions"] in ([13], [14])'
        if source.count(scope) != 2:
            raise ValueError("serial entry and exit scopes diverged")
        source = source.replace(scope, f'(({scope}) or (frame["layer"] in {THIRD!r} and frame["positions"] == [13]))')
        anchor = f'frame is not None and frame["layer"] in {EARLIER!r} and frame["positions"] == [12, 13, 14, 15]'
        source = replace(source, anchor, anchor.replace(repr(EARLIER), repr(EARLIER + THIRD)))
    else:
        source = replace(source, 'attention7_packet in ([13], [12, 13, 14, 15])',
                         'attention7_packet in ([13], [14], [12, 13, 14, 15])')
        source = replace(source, 'for pos in attention7_packet if pos == 13',
                         'for pos in attention7_packet if pos in (13, 14)')
        if role == "control":
            anchor = f'{EARLIER!r} if step in (2, 3) else (0,)'
            source = replace(source, anchor, f'{EARLIER + THIRD!r} if step == 2 else ({EARLIER!r} if step == 3 else (0,))')
        else:
            source = replace(source, 'Path("/ie026-capture"), attention7_stages[13])',
                             'Path("/ie026-capture"), attention7_stages[13], attention7_stages[14])')
            source = replace(source, 'rank, folder, shadow):', 'rank, folder, shadow, later_shadow):')
            anchor = '                        shadow["core"]["paged_shadow"] = fingerprints(result.reshape_as(output), [1])'
            source = replace(source, anchor, anchor + '''
                        later_shadow["core"]["paged_shadow"] = fingerprints(result.reshape_as(output), [2])
''')
    compile(source, "<Qwen3.8 third GDN cohort>", "exec")
    return source

def stage_fourth(raw, role):
    if sha256(raw).hexdigest() != FOURTH_SOURCES[role]:
        raise ValueError("verified fourth-cohort source drift")
    source = raw.decode()
    earlier = EARLIER + THIRD
    if role == "gdn":
        scope = f'((frame["layer"] in {EARLIER!r} and frame["positions"] in ([13], [14])) or (frame["layer"] in {THIRD!r} and frame["positions"] in ([13], [14])))'
        if source.count(scope) != 2:
            raise ValueError("serial entry and exit scopes changed")
        source = source.replace(scope, f'(({scope}) or (frame["layer"] in {FOURTH!r} and frame["positions"] == [13]))')
        anchor = f'frame is not None and frame["layer"] in {earlier!r} and frame["positions"] == [12, 13, 14, 15]'
        source = replace(source, anchor, anchor.replace(repr(earlier), repr(earlier + FOURTH)))
    else:
        source = replace(source, 'attention11_packet in ([13], [12, 13, 14, 15])',
                         'attention11_packet in ([13], [14], [12, 13, 14, 15])')
        source = replace(source, 'for pos in attention11_packet if pos == 13',
                         'for pos in attention11_packet if pos in (13, 14)')
        if role == "control":
            anchor = f'{earlier!r} if step in (2, 3) else (0,)'
            source = replace(source, anchor, f'{earlier + FOURTH!r} if step == 2 else ({earlier!r} if step == 3 else (0,))')
        else:
            source = replace(source, 'Path("/ie026-capture"), attention11_stages[13])',
                             'Path("/ie026-capture"), attention11_stages[13], attention11_stages[14])')
            source = replace(source, 'def observe_layer_eleven_attention(runner, stack, packet, role, rank, folder, shadow):',
                             'def observe_layer_eleven_attention(runner, stack, packet, role, rank, folder, shadow, later_shadow):')
            start = source.index("\ndef observe_layer_eleven_attention(")
            stop = source.index("\ndef observe_layer_fifteen_attention(", start)
            anchor = '                    shadow["core"]["paged_shadow"] = fingerprints(result.reshape_as(output), [1])'
            helper = replace(source[start:stop], anchor, anchor + '\n                    later_shadow["core"]["paged_shadow"] = fingerprints(result.reshape_as(output), [2])')
            source = source[:start] + helper + source[stop:]
    compile(source, "<Qwen3.8 fourth GDN cohort>", "exec")
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("role", choices=SOURCES)
    parser.add_argument("--fourth", action="store_true")
    args = parser.parse_args()
    transform = stage_fourth if args.fourth else stage
    print(transform(args.source.read_bytes(), args.role), end="")
