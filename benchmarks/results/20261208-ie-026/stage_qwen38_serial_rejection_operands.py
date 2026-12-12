"""Add operand digests to the frozen position-24 layer-40 rejection."""

import argparse
from pathlib import Path


def stage(gdn_source, observer_source, *, capture_tensors=False):
    gdn = gdn_source.read_text()
    observer = observer_source.read_text()
    call = "                log_band_rejection(band, layer, mismatch)"
    logger = "def log_band_rejection(frame, layer, mismatch):"
    payload = '        completed_layers=completed,\n    )\n    fd = os.open(path'
    if any(data.count(anchor) != 1 for data, anchor in (
        (gdn, call), (observer, logger), (observer, payload),
    )):
        raise ValueError("unexpected guarded rejection source")
    gdn = gdn.replace(call, call + """
                if bp == 24 and layer == 40:
                    from ie026_gdn_boundary import record_layer40_operands
                    record_layer40_operands(band, layer, mismatch, sc, rs)""")
    if capture_tensors:
        anchor = "                    record_layer40_operands(band, layer, mismatch, sc, rs)"
        gdn = gdn.replace(anchor, anchor + """
                    capture_layer40_tensors(
                        band, sc, rs, sd, conv_state[ss], mixed_qkv[0], conv_weights,
                        ssm_state[ss], a[0], b[0], self.A_log.float(), self.dt_bias.float(),
                    )""").replace(
            "from ie026_gdn_boundary import record_layer40_operands",
            "from ie026_gdn_boundary import record_layer40_operands, capture_layer40_tensors",
        )
    observer += '''

def record_layer40_operands(frame, layer, mismatch, conv, rec):
    if (frame["role"], frame["packet"], frame["rank"], layer, mismatch) not in (
        ("control", [24], 0, 40, ["current", "a", "b"]),
        ("control", [24], 1, 40, ["current", "a", "b"]),
    ):
        raise ValueError("unexpected layer-40 rejection witness")
    path = Path(f"/ie026-capture/layer40-rejection-operands-rank{frame['rank']}.json")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as sink:
        json.dump(dict(rank=frame["rank"], position=24, layer=40, conv=conv, rec=rec), sink)
'''
    if capture_tensors:
        observer += '''

def capture_layer40_tensors(frame, conv, rec, digest, history, current, weight,
                            state, a, b, A_log, dt_bias):
    values = dict(history=history, current=current, weight=weight, entry_state=state,
                  a=a, b=b, A_log=A_log, dt_bias=dt_bias)
    if sum(value.numel() * value.element_size() for value in values.values()) > 2 * 1024**2:
        raise ValueError("layer-40 serial operand capture exceeds two MiB")
    cpu = {key: value.detach().cpu().contiguous().clone() for key, value in values.items()}
    if {key: digest(value) for key, value in cpu.items()} != conv | rec:
        raise ValueError("layer-40 serial operand capture changed bytes")
    path = Path(f"/ie026-capture/layer40-serial-operands-rank{frame['rank']}.pt")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as sink:
        torch.save(cpu, sink)
'''
    compile(gdn, str(gdn_source), "exec")
    compile(observer, str(observer_source), "exec")
    gdn_source.write_text(gdn)
    observer_source.write_text(observer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gdn_source", type=Path)
    parser.add_argument("observer_source", type=Path)
    parser.add_argument("--capture-tensors", action="store_true")
    stage(**vars(parser.parse_args()))
