"""Stage a one-row causal intervention on the authenticated Qwen3.8 held-out packet."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path

from assess_qwen38_norm_invariance import validate
from stage_qwen38_holdout_recurrent import replace


SOURCE = "7954880d7e91b1e9387facbf2532a045f1081781b8699141e3009b741c55b211"
BEFORE = '''        norm_capture.update(hidden=hidden.detach().cpu().clone(),
'''
AFTER = '''                            added=added.detach().cpu().clone(), eps=float(module.variance_epsilon))
'''
APPLY = '''
        if not apply_norm:
            return
        from radiance_norm17_screen import fixed_row

        rank = torch.distributed.get_rank()
        ref = HOLDOUT_NORM_REFS[rank]
        if [pos for _, pos in targets] != [12, 13, 14, 15] or indices != [0, 1, 2, 3]:
            raise ValueError("held-out norm packet placement changed")
        got = {key: [digest(tensor[i]) for i in range(4)]
               for key, tensor in norm_capture.items() if key not in ("weight", "eps", "device_inputs")}
        if (got != ref["stock"] or digest(module.weight) != ref["weight"]
                or norm_capture["eps"] != ref["eps"]):
            raise ValueError("held-out norm operands or stock output drifted")
        hidden, residual = norm_capture.pop("device_inputs")
        output, replay_added = fixed_row(hidden, residual, module.weight, module.variance_epsilon, True)
        if digest(output[0]) != ref["serial"] or not torch.equal(replay_added, added):
            raise ValueError("held-out norm missed serial or residual reference")
        replacement = normalized.clone()
        replacement[0].copy_(output[0])
        if not torch.equal(replacement[1:], normalized[1:]):
            raise ValueError("held-out norm changed peer rows")
        bridge["norm-intervention"] = dict(rank=rank, position=12, peers_exact=True,
                                          residual_exact=True, output=digest(replacement[0]))
        return replacement, added
'''


def stage(source, receipt, capture):
    from assess_qwen38_holdout_norm_capture import capture as read_capture, digest

    raw = source.read_bytes()
    if sha256(raw).hexdigest() != SOURCE:
        raise ValueError("held-out decoder source drifted")
    evidence = json.loads(receipt.read_text())
    validate(evidence)
    refs = {}
    for row in evidence["capture_assessment"]["observations"]:
        rank = row["rank"]
        loaded = {}
        for role in ("control", "mtp"):
            record, file_digest = read_capture(capture, role, rank)
            if row["captures"][role] != file_digest:
                raise ValueError("private capture changed since qualification")
            loaded[role] = record["operands"]
        refs[rank] = dict(
            stock={key: [digest(value) for value in tensor]
                   for key, tensor in loaded["mtp"].items() if key != "weight"},
            weight=digest(loaded["mtp"]["weight"]), eps=row["eps"],
            serial=digest(loaded["control"]["normalized"][0]),
        )
    text = replace(raw.decode(), 'FOCAL={13,14,26}', f'HOLDOUT_NORM_REFS = {refs!r}\nFOCAL={{13,14,26}}')
    text = replace(text, '    capture_norm = os.getenv("RADIANCE_IE026_HOLDOUT_NORM_CAPTURE") == "1"',
                '    apply_norm = os.getenv("RADIANCE_IE026_HOLDOUT_NORM_APPLY") == "1"\n'
                '    capture_norm = apply_norm or os.getenv("RADIANCE_IE026_HOLDOUT_NORM_CAPTURE") == "1"')
    text = replace(text, BEFORE,
                '        if apply_norm:\n            norm_capture["device_inputs"] = (hidden, residual)\n'
                + BEFORE)
    text = replace(text, AFTER, AFTER + APPLY)
    text = replace(text, '        if set(bridge) != expected:',
                '        if apply_norm:\n            expected.add("norm-intervention")\n'
                '        if set(bridge) != expected:')
    ast.parse(text)
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "receipt", "capture"):
        parser.add_argument(name, type=Path)
    print(stage(**vars(parser.parse_args())), end="")
