"""Scope the existing native serial GDN route to two later held-out rows."""

import argparse
from hashlib import sha256
from pathlib import Path

from stage_qwen38_holdout_recurrent import replace
from stage_qwen38_shared_serial import TAIL_COHORT

SOURCE = "081386127f1d632416a213b67413fa8d8c6bd4811ff2d10ea21b92692d2036d9"


def stage(raw):
    if sha256(raw).hexdigest() != SOURCE:
        raise ValueError("held-out combined GDN source drift")
    source = raw.decode()
    source = replace(
        source,
        f'frame["layer"] in {TAIL_COHORT!r}\n            and frame["positions"] == [12]',
        f'''((frame["layer"] in {TAIL_COHORT!r} and frame["positions"] == [12])
                 or (frame["layer"] == 0 and frame["positions"] in ([13], [14])))''',
    )
    source = replace(
        source,
        '        frame["states"]["shared_serial_verify_applied"] = True',
        '''        if frame["layer"] == 0:
            states(self.prefix, "later_serial_exit", conv_state, ssm_state, sidx, accepted)
        frame["states"]["shared_serial_verify_applied"] = True''',
    )
    source = replace(
        source,
        '        if focal_recurrence:\n            save_holdout_recurrent("mtp", dict(',
        '''        if frame is not None and frame["layer"] == 0 and frame["positions"] == [12, 13, 14, 15]:
            from ie026_gdn_boundary import checked_slots
            checked_slots(sidx[:1], md.num_accepted_tokens, cu, len(ssm_state))
            gdn_states(self.prefix, "later_packet_exit", conv_state, ssm_state,
                       sidx[:1], md.num_accepted_tokens)
        if focal_recurrence:
            save_holdout_recurrent("mtp", dict(''',
    )
    compile(source, "<Qwen3.8 later serial GDN probe>", "exec")
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    print(stage(parser.parse_args().source.read_bytes()), end="")
