"""Add passive position-15 reads to frozen target and verifier observers without changing forward geometry."""

from hashlib import sha256
from pathlib import Path
import inspect

BASE = {
    "control": "193780b894924428be09d59e12908252092e19aacede1c61fd46cda1f5b7c7c2",
    "mtp": "8fbe302d987174eb50190da4b6d2f944f8cd27fec64b4e5c27cf0eca421f0dff",
}


def select_position15(mode, original, selected, logical):
    if 15 not in logical:
        return original
    expected = (
        ([0], [15], [])
        if mode == "control"
        else ([0, 1, 2, 3], [14, 15, 16, 17], [(0, 14)])
    )
    if (selected, logical, original) != expected:
        raise ValueError("unexpected marked position-15 placement")
    return sorted([*original, (selected[logical.index(15)], 15)])


def stage(source, mode):
    if mode not in BASE or sha256(source.encode()).hexdigest() != BASE[mode]:
        raise ValueError("observer or role differs from sealed source")
    old = "    targets=[(i,int(flat[0,i])) for i in local if int(flat[0,i]) in FOCAL]"
    if source.count(old) != 1:
        raise ValueError("ambiguous target selector")
    source = source.replace(
        old,
        old
        + f"""
    baseline_targets=targets
    if Path("/ie026-capture/position15-enabled").is_file():
        logical=flat[0,local].tolist()
        if 15 in logical:
            axes=flat[:,local].tolist()
            if any(axis!=logical for axis in axes) or torch.distributed.get_world_size()!=2:
                raise ValueError("position-15 TP or text-axis contract changed")
            targets=select_position15({mode!r},baseline_targets,local,logical)
""",
        1,
    )
    counter = '    step=getattr(runner,"_ie026_trace_step",0)'
    if source.count(counter) != 1:
        raise ValueError("native counter anchor changed")
    source = source.replace(
        counter,
        """    if baseline_targets and any(pos==13 for _,pos in baseline_targets):
        if scheduler_output.num_scheduled_tokens[picked[0]]!=14 or local!=[13] or baseline_targets!=[(13,13)]:
            raise ValueError("unexpected marked request start")
        runner._ie026_trace_step=0
"""
        + counter,
    )
    if mode == "mtp":
        for a, b in [
            (
                'intervene = 14 in frame["positions"]',
                "intervene = any(position==14 for _,position in baseline_targets)",
            ),
            (
                'frame["positions"] != [14] or indices != [0]',
                "baseline_targets != [(0,14)]",
            ),
            (
                '"attention_inputs": fingerprints(args, indices)',
                '"attention_inputs": fingerprints(args, [0])',
            ),
        ]:
            if source.count(a) != 1:
                raise ValueError("missing verifier control")
            source = source.replace(a, b)
    source += "\n" + inspect.getsource(select_position15)
    compile(source, "<position15-emitter>", "exec")
    return source


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=BASE)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    with a.dest.open("x") as f:
        f.write(stage(a.source.read_text(), a.mode))
