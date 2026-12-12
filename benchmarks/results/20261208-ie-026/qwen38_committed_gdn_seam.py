"""Scope passive GDN and decoder observations to one committed packet row."""

from contextlib import contextmanager, ExitStack
import json
import os
from pathlib import Path


def seam_rows(frame, prefix, site, values, digest):
    seam = frame.get("gdn_seam") if frame is not None else None
    if seam is None or not prefix.endswith(f".layers.{seam['layer']}.linear_attn"):
        return
    if site in seam["gdn"]:
        raise ValueError("duplicate GDN seam observation")
    offset = seam["offset"]
    if any(value is not None and (value.ndim < 2 or value.shape[0] <= offset)
           for value in values):
        raise ValueError("invalid GDN seam tensor geometry")
    seam["gdn"][site] = [None if value is None else digest(value[offset]) for value in values]


@contextmanager
def observe_gdn_seam(runner, frame, layer, position, packet, fingerprint, layer_pattern):
    expected = [position] if frame["role"] == "control" else packet
    if frame["packet"] != expected:
        yield
        return
    offset = expected.index(position)
    if offset not in frame["indices"] or frame["rank"] not in (0, 1):
        raise ValueError("unobserved GDN seam row")
    selected, = (
        module for name, module in runner.model.named_modules()
        if (match := layer_pattern.search(name))
        and int(match[1]) == layer and type(module).__name__ == "Qwen3_5DecoderLayer"
    )
    if selected.layer_type != "linear_attention":
        raise ValueError("GDN seam requires linear attention")
    seam = dict(rank=frame["rank"], role=frame["role"], packet=expected,
                position=position, layer=layer, offset=offset, gdn={}, modules={})
    frame["gdn_seam"] = seam

    def observe(name):
        def hook(_module, args, kwargs, out):
            if name in seam["modules"]:
                raise ValueError("duplicate decoder seam observation")
            seam["modules"][name] = dict(
                args=fingerprint(args, [offset]),
                kwargs={k: fingerprint(v, [offset]) for k, v in kwargs.items()
                        if k in ("hidden_states", "residual", "x")},
                output=fingerprint(out, [offset]),
            )
        return hook

    try:
        with ExitStack() as stack:
            for name, module in (
                ("input_norm", selected.input_layernorm),
                ("post_norm", selected.post_attention_layernorm),
                ("gate_up", selected.mlp.gate_up_proj),
                ("down", selected.mlp.down_proj),
            ):
                stack.callback(module.register_forward_hook(observe(name), with_kwargs=True).remove)
            yield
    finally:
        del frame["gdn_seam"]
        # A later decoder may reject the row. Preserve the completed focal layer.
        if len(seam["modules"]) == 4:
            path = Path(f"/ie026-capture/gdn-seam-{position}-layer{layer}-rank{frame['rank']}.json")
            payload = json.dumps(seam)
            try:
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                if path.read_text() != payload:
                    raise ValueError("repeated focal GDN seam changed") from None
            else:
                with os.fdopen(fd, "w") as sink:
                    sink.write(payload)
