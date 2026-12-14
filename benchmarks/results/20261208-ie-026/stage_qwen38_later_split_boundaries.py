"""Observe the later layer-five MLP and layer-seven attention in one run."""

import argparse
from hashlib import sha256
from pathlib import Path

from stage_qwen38_holdout_recurrent import replace
from stage_qwen38_later_attention import HOOK

SOURCE = {
    "control": "1cb3f34f638b904b7be1bed99b13307070fd2a9f61f4dad381a5c533ed86acbf",
    "mtp": "55e53b01339ea4fbc664d0b221886bcf049ae05dd2e4793b42eccecf5a6774c5",
}

MLP_HOOK = '''
            mlp_packet = [pos for _, pos in targets]
            if mlp_packet in ([14], [12, 13, 14, 15]):
                decoder5 = modules[5]
                mlp5 = decoder5.mlp
                if type(mlp5).__name__ != "Qwen2MoeMLP" or mlp5.expert_gate is not None:
                    raise ValueError("unexpected dense layer-five MLP descriptor")
                mlp_row = mlp_packet.index(14)
                mlp_stages = {}

                def mlp_capture(site):
                    def record(_module, args, kwargs, output):
                        if site in mlp_stages:
                            raise ValueError("duplicate layer-five tap")
                        mlp_stages[site] = {
                            "inputs": fingerprints(args + tuple(kwargs.values()), [mlp_row]),
                            "output": fingerprints(output, [mlp_row]),
                        }
                        if site == "mlp":
                            if list(mlp_stages) != ["norm", "gate_up", "activation", "down", "mlp"]:
                                raise ValueError("incomplete layer-five path")
                            rank = torch.distributed.get_rank()
                            path = Path(f"/ie026-capture/later-layer5-p14-rank{rank}.json")
                            with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as out:
                                json.dump({"rank": rank, "position": 14, "packet": mlp_packet,
                                           "stages": mlp_stages}, out)
                    return record

                layer5_sites = (("norm", decoder5.post_attention_layernorm), ("gate_up", mlp5.gate_up_proj),
                                ("activation", mlp5.act_fn), ("down", mlp5.down_proj), ("mlp", mlp5))
                for site, module in layer5_sites:
                    stack.callback(module.register_forward_hook(mlp_capture(site), with_kwargs=True).remove)

'''


def stage(raw, role):
    if sha256(raw).hexdigest() != SOURCE[role]:
        raise ValueError("later GDN observer source drift")
    new_hook = (HOOK.replace("later_", "attention7_").replace("modules[3]", "modules[7]")
                .replace("([13], [14], [12, 13, 14, 15])", "([13], [12, 13, 14, 15])")
                .replace("if pos in (13, 14)", "if pos == 13")
                .replace("later-attention-p", "later-layer7-p"))
    source = raw.decode()
    anchor = "        with ExitStack() as stack:\n"
    source = replace(source, anchor, anchor + MLP_HOOK + new_hook)
    if role == "mtp":
        start = source.index("\ndef observe_successor_attention(")
        stop = source.index("\ndef observe_layer_eleven_attention(", start)
        call = '''                observe_successor_attention(runner, stack, [pos for _, pos in targets],
                                            'mtp', torch.distributed.get_rank(), Path("/ie026-capture"))'''
        helper = replace(source[start:stop], "rank, folder):", "rank, folder, shadow):")
        anchor = '                    stages[site]["paged"] = fingerprints(result.reshape_as(output), [0])'
        helper = replace(helper, anchor,
                         anchor + '\n                    if shadow is not None:\n'
                                  '                        shadow["core"]["paged_shadow"] = fingerprints(result.reshape_as(output), [1])')
        source = source[:start] + helper + source[stop:]
        source = replace(source, call, call[:-1] + ", attention7_stages[13])")
    compile(source, "<Qwen3.8 later split-boundary observer>", "exec")
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("role", choices=SOURCE)
    args = parser.parse_args()
    print(stage(args.source.read_bytes(), args.role), end="")
