"""Scope the existing native serial GDN route to two later held-out rows."""

import argparse
from hashlib import sha256
from pathlib import Path

from stage_qwen38_holdout_recurrent import replace
from stage_qwen38_shared_serial import TAIL_COHORT

SOURCE = "081386127f1d632416a213b67413fa8d8c6bd4811ff2d10ea21b92692d2036d9"


CONTROL_OBSERVER = "5ec4a39b75c15df46a74f6d9f9b758ed78b987089a5f6687395be11d2fddd5af"
COHORTS = ((0,), (0, 1, 2), (0, 1, 2, 4, 5, 6))


def stage(raw, layers=(0,)):
    if layers not in COHORTS:
        raise ValueError("unknown later serial GDN cohort")
    if sha256(raw).hexdigest() != SOURCE:
        raise ValueError("held-out combined GDN source drift")
    source = raw.decode()
    source = replace(
        source,
        f'frame["layer"] in {TAIL_COHORT!r}\n            and frame["positions"] == [12]',
        f'''((frame["layer"] in {TAIL_COHORT!r} and frame["positions"] == [12])
                 or (frame["layer"] in {layers!r} and frame["positions"] in ([13], [14])))''',
    )
    source = replace(
        source,
        '        frame["states"]["shared_serial_verify_applied"] = True',
        f'''        if frame["layer"] in {layers!r} and frame["positions"] in ([13], [14]):
            states(self.prefix, "later_serial_exit", conv_state, ssm_state, sidx, accepted)
        frame["states"]["shared_serial_verify_applied"] = True''',
    )
    source = replace(
        source,
        '        if focal_recurrence:\n            save_holdout_recurrent("mtp", dict(',
        f'''        if frame is not None and frame["layer"] in {layers!r} and frame["positions"] == [12, 13, 14, 15]:
            from ie026_gdn_boundary import checked_slots
            checked_slots(sidx[:1], md.num_accepted_tokens, cu, len(ssm_state))
            gdn_states(self.prefix, "later_packet_exit", conv_state, ssm_state,
                       sidx[:1], md.num_accepted_tokens)
        if focal_recurrence:
            save_holdout_recurrent("mtp", dict(''',
    )
    compile(source, "<Qwen3.8 later serial GDN probe>", "exec")
    return source

def stage_control_observer(raw, layers):
    if layers not in COHORTS or sha256(raw).hexdigest() != CONTROL_OBSERVER:
        raise ValueError("unrecognized serial observer or cohort")
    source = replace(raw.decode(), " if step == 1 else (0,)\n",
                     f" if step == 1 else ({layers!r} if step in (2, 3) else (0,))\n")
    compile(source, "<Qwen3.8 consecutive-row layer observer>", "exec")
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--layers", nargs="+", type=int, default=[0])
    parser.add_argument("--control-observer", action="store_true")
    args = parser.parse_args()
    transform = stage_control_observer if args.control_observer else stage
    print(transform(args.source.read_bytes(), tuple(args.layers)), end="")
