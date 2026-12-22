"""Patch only a private build copy of the pinned standalone architecture."""

import hashlib
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
source = Path(sys.argv[1]).read_bytes()
if (
    hashlib.sha256(source).hexdigest()
    != "34cad8748790a88f6cf0fe78417e8b57ecc750bd4c8d39df9b543c1b6961bc69"
):
    raise SystemExit("architecture changed, review descriptor and span semantics")
s = source.decode()


def change(old, new):
    global s
    if s.count(old) != 1:
        raise SystemExit(f"expected unique anchor: {old}")
    s = s.replace(old, new)


a = 'm.w_tok = decl_w(b, nm.f("token_embd.weight"), RAD_BF16,'
change(
    a,
    a.replace("RAD_BF16", 'weight_codes_dtype(b, nm.f("token_embd.weight"), RAD_BF16)'),
)
a = "    if (m.rotated_i8 && (g.n_embd % m.rot_group"
change(a, (here / "muse_ffn.inc").read_text() + a)
a = "        return L.declare(b, nm, g, base, n_out, n_in, shard, grp_layer((int)l), src, a, y, 0,\n                         parts);"
change(
    a,
    """        const bool ff = strstr(base, ".ffn_gate_up") || strstr(base, ".ffn_down");
        return L.declare(b, nm, g, base, n_out, n_in, shard, grp_layer((int)l), src, a, y, 0,
                         parts, ff ? ff_lo : 0, ff ? ff_hi : 0);""",
)
a = "        if (m.calib.records(l)) {"
change(
    a,
    a
    + "\n            if (ff_hi) return RAD_E_UNSUPPORTED; // unequal calibration shards",
)
Path(sys.argv[2]).write_text('#include "trellis_partition.h"\n' + s)
