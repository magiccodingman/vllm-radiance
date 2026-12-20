"""Stage one passive layer-14 gate projection capture per rank and lane."""

import argparse
import re
from pathlib import Path
import shutil
import subprocess

from stage_qwen38_committed_attention import checksum, once


HOOK = '''
            if (role, packet) in (("control", [17]), ("mtp", [17, 18, 19, 20])):
                layer, = (module for name, module in runner.model.named_modules()
                          if (match := LAYER.search(name)) and int(match[1]) == 14
                          and "DecoderLayer" in type(module).__name__)

                def observe_gate(module, args, result):
                    value, = args
                    out, bias = result
                    weight = module.weight
                    n = len(packet)
                    if (bias is not None or value.ndim != 2 or weight.ndim != 2
                            or value.dtype != torch.bfloat16 or out.dtype != torch.bfloat16
                            or weight.dtype != torch.bfloat16 or value.shape[0] != n
                            or value.shape[1] != weight.shape[1] or out.shape != (n, 48)
                            or weight.shape[0] != 48
                            or sum(x.numel() * x.element_size() for x in (value, weight, out)) > 1048576):
                        raise ValueError("layer-14 gate projection descriptor changed")
                    path = folder / f"gate17-l14-rank{rank}.pt"
                    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                    with os.fdopen(fd, "wb") as stream:
                        torch.save(dict(rank=rank, role=role, packet=packet,
                                        input=value.cpu().clone(), output=out.cpu().clone(),
                                        weight=weight.cpu().clone()), stream)

                stack.callback(layer.linear_attn.in_proj_ba.register_forward_hook(observe_gate).remove)
'''


NORM_HOOK = """
                if type(layer.input_layernorm).__name__ != "GemmaRMSNorm":
                    raise ValueError("layer-14 RMSNorm weight convention changed")
                norm_inputs = {}
                n = len(packet)

                def save_norm_inputs(_module, args):
                    if norm_inputs or len(args) != 2 or any(
                        x.dtype != torch.bfloat16 or x.shape != (n, 5120) for x in args
                    ):
                        raise ValueError("layer-14 input norm operands changed")
                    norm_inputs.update(hidden=args[0].detach().cpu().clone(),
                                       residual=args[1].detach().cpu().clone())

                def observe_norm(module, _args, result):
                    normalized, added = result
                    weight = module.weight
                    tensors = (norm_inputs["hidden"], norm_inputs["residual"], normalized, added, weight)
                    if (any(x.dtype != torch.bfloat16 for x in tensors)
                            or any(x.shape != (n, 5120) for x in tensors[:4])
                            or weight.shape != (5120,)
                            or sum(x.numel() * x.element_size() for x in tensors) > 262144):
                        raise ValueError("layer-14 input norm descriptor changed")
                    path = folder / f"norm17-l14-rank{rank}.pt"
                    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                    with os.fdopen(fd, "wb") as stream:
                        torch.save(dict(rank=rank, role=role, packet=packet,
                                        eps=float(module.variance_epsilon),
                                        operands={key: x.detach().cpu().clone()
                                                  for key, x in zip(("hidden", "residual", "normalized",
                                                                    "added", "weight"), tensors, strict=True)}),
                                   stream)

                stack.callback(layer.input_layernorm.register_forward_pre_hook(save_norm_inputs).remove)
                stack.callback(layer.input_layernorm.register_forward_hook(observe_norm).remove)
"""


APPLY_HOOK = """
                    from radiance_norm17_screen import fixed_row
                    from ie026_native_trace import digest

                    ref = NORM17_CAUSAL_REFS[rank]
                    got = {
                        "hidden": digest(norm_inputs["hidden"][0]),
                        "residual": digest(norm_inputs["residual"][0]),
                        "weight": digest(weight),
                        "stock": digest(normalized[0]),
                        "added": digest(added[0]),
                    }
                    if got != ref["stock"] or digest(_args[0][0]) != got["hidden"] \
                            or digest(_args[1][0]) != got["residual"]:
                        raise ValueError("causal RMSNorm operands or stock outputs drifted")
                    output, replay_added = fixed_row(_args[0], _args[1], weight,
                                                     module.variance_epsilon, True)
                    if digest(output[0]) != ref["serial"] or not torch.equal(replay_added, added):
                        raise ValueError("causal RMSNorm failed serial or residual reference")
                    replacement = normalized.clone()
                    replacement[0].copy_(output[0])
                    path = folder / f"norm17-applied-rank{rank}.json"
                    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                    with os.fdopen(fd, "w") as stream:
                        json.dump(dict(rank=rank, packet=packet, layer=14,
                                       output=digest(replacement[0]),
                                       stock=digest(normalized[0]),
                                       peers_exact=torch.equal(replacement[1:], normalized[1:]),
                                       residual_exact=True), stream)
                    return replacement, added
"""


def probe_packet(position, role):
    if not 17 <= position <= 24:
        raise ValueError("probe requires a position in a registered verifier packet")
    if role == "control":
        return [position]
    start = 17 if position <= 20 else 21
    return list(range(start, start + 4))


def sealed_norm_refs(capture, position, layer):
    import hashlib
    import torch

    def digest(tensor):
        return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy()).hexdigest()

    refs = {}
    for rank in (0, 1):
        rows = {}
        for link in ("control", "mtp"):
            path = capture.with_name(f"{capture.name}-{link}") / f"capture/{link}/norm{position}-l{layer}-rank{rank}.pt"
            row = torch.load(path, map_location="cpu", weights_only=True)
            if (row["rank"], row["role"], row["packet"]) != (
                rank, link, probe_packet(position, link)
            ):
                raise ValueError("wrong RMSNorm reference capture")
            rows[link] = row["operands"]
        a, b = rows["control"], rows["mtp"]
        focal = probe_packet(position, "mtp").index(position)
        stock = {key: digest(b[key][focal]) for key in ("hidden", "residual", "added")}
        if any(digest(a[key][0]) != value for key, value in stock.items()) \
                or digest(a["weight"]) != digest(b["weight"]):
            raise ValueError("RMSNorm reference operands do not match")
        stock.update(weight=digest(b["weight"]), stock=digest(b["normalized"][focal]))
        expected = digest(a["normalized"][0])
        if stock["stock"] == expected:
            raise ValueError("RMSNorm causal reference lacks stock discrepancy")
        refs[rank] = dict(stock=stock, serial=expected)
    return refs


def specialize_probe(body, position, layer):
    """Bind and isolate one set of hooks in a shared rollover observer."""
    gate_hook = HOOK.replace('("control", [17])', f'("control", [{position}])')
    gate_hook = gate_hook.replace("[17, 18, 19, 20]", repr(probe_packet(position, "mtp")))
    gate_hook = gate_hook.replace("int(match[1]) == 14", f"int(match[1]) == {layer}")
    gate_hook = gate_hook.replace("gate17-l14", f"gate{position}-l{layer}")
    body = body.replace("norm17-l14", f"norm{position}-l{layer}")
    probe = gate_hook + body
    for name in ("norm_inputs", "save_norm_inputs", "observe_norm", "observe_gate"):
        probe = re.sub(rf"\b{name}\b", f"{name}_p{position}_l{layer}", probe)
    return probe


def stage(root, source, manifest, role, norm=False, apply_reference=None, position=17, layer=14):
    if position not in range(17, 25) or layer not in range(64) or layer % 4 == 3:
        raise ValueError("probe requires a GDN site in the authenticated packet")
    if apply_reference is not None and (position, layer) not in {(17, 14), (18, 10), (22, 1)}:
        raise ValueError("focal substitution requires a qualified position and layer")
    if apply_reference is not None and not (norm and role == "mtp"):
        raise ValueError("RMSNorm apply requires the isolated MTP norm lane")
    source_manifest = source / "target/inputs.sha256"
    if checksum(source_manifest) != manifest:
        raise ValueError("wrong gate capture predecessor")
    subprocess.run(["sha256sum", "--check", "--quiet", source_manifest], check=True)
    root.mkdir(mode=0o700)
    for name in ("target", "gate"):
        shutil.copytree(source / name, root / name, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("run.sh", "stream.py"):
        shutil.copy2(source / name, root / name)
    (root / f"capture/{role}").mkdir(parents=True, mode=0o700)
    file = root / "target/ie026_gdn_boundary.py"
    anchor = '            yield\n        if (\n            set(f["layers"]) != set(range(64))'
    body = NORM_HOOK if norm else ""
    source_text = file.read_text()
    additions = []
    if apply_reference is not None:
        symbol = f"NORM_CAUSAL_P{position}_L{layer}"
        application = APPLY_HOOK.replace("NORM17_CAUSAL_REFS", symbol)
        if position != 17:
            focal = probe_packet(position, "mtp").index(position)
            application = application.replace("norm17-applied", f"norm{position}-applied")
            application = application.replace("layer=14", f"layer={layer}")
            for name in ('norm_inputs["hidden"]', 'norm_inputs["residual"]',
                         "normalized", "added", "_args[0]", "_args[1]", "output", "replacement"):
                application = application.replace(f"{name}[0]", f"{name}[{focal}]")
            application = application.replace(
                "torch.equal(replacement[1:], normalized[1:])",
                f"torch.equal(replacement[:{focal}], normalized[:{focal}]) "
                f"and torch.equal(replacement[{focal + 1}:], normalized[{focal + 1}:])",
            )
        body = once(body, "                stack.callback(layer.input_layernorm.register_forward_pre_hook",
                    application + "\n                stack.callback(layer.input_layernorm.register_forward_pre_hook")
        source_text += f"\n{symbol} = {sealed_norm_refs(apply_reference, position, layer)!r}\n"
        kernel = root / "target/radiance_norm17_screen.py"
        if not kernel.exists():
            shutil.copy2(Path(__file__).with_name("replay_qwen38_norm17.py"), kernel)
            launch = root / "target/launch.sh"
            launch.write_text(once(
                launch.read_text(), ' -e ROCR_VISIBLE_DEVICES=0,1',
                ' -v "$r/target/radiance_norm17_screen.py:/opt/vllm/lib/python3.12/site-packages/radiance_norm17_screen.py:ro"'
                ' -e ROCR_VISIBLE_DEVICES=0,1',
            ))
            additions.append(kernel)
    probe = specialize_probe(body, position, layer)
    staged = once(source_text, anchor, probe + anchor)
    compile(staged, str(file), "exec")
    file.write_text(staged)
    entries = []
    for line in source_manifest.read_text().splitlines():
        _, name = line.split("  ", 1)
        path = Path(name)
        if path.is_relative_to(source):
            local = root / path.relative_to(source)
            if not local.exists():
                local.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, local)
            path = local
        entries.append(path)
    if file not in entries:
        raise ValueError("gate observer missing from manifest")
    entries.extend(additions)
    out = root / "target/inputs.sha256"
    out.write_text("".join(f"{checksum(path)}  {path}\n" for path in entries))
    subprocess.run(["sha256sum", "--check", "--quiet", out], check=True)
    return checksum(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("manifest")
    parser.add_argument("role", choices=("control", "mtp"))
    parser.add_argument("--norm", action="store_true")
    parser.add_argument("--apply-reference", type=Path)
    parser.add_argument("--position", type=int, default=17)
    parser.add_argument("--layer", type=int, default=14)
    print(stage(**vars(parser.parse_args())))
