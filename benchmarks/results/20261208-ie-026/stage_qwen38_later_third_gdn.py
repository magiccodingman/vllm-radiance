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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("role", choices=SOURCES)
    args = parser.parse_args()
    print(stage(args.source.read_bytes(), args.role), end="")
