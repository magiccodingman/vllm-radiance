"""Capture pre-forward normalization and apply the authenticated layer-seven row."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from stage_qwen38_holdout_recurrent import replace

SOURCE = {
    "control": "ddfa1e1177a19e0bfaea2a7bcf8da08dd39b37b5ddbd1b9e8746520782e3201d",
    "mtp": "2b345ed5dee0ad377439b7a67d7637ac8e15d139e84111ee9561de56e5fb27f5",
}

NORM_HOOK = '''
                norm_inputs = {}

                def save_norm_inputs(module, args, kwargs):
                    values = args + tuple(kwargs.values())
                    if norm_inputs or len(values) != 2:
                        raise ValueError("unexpected layer-five pre-forward operands")
                    hidden, residual = values
                    weight = module.weight
                    if (weight.ndim != 1 or not 0 < weight.numel() <= 16384
                            or weight.dtype != torch.bfloat16
                            or any(t.dtype != torch.bfloat16 or t.shape != (len(mlp_packet), weight.numel())
                                   for t in (hidden, residual))):
                        raise ValueError("layer-five normalization exceeds captured descriptor")
                    norm_inputs.update(hidden=hidden.detach().contiguous().clone(),
                                       residual=residual.detach().contiguous().clone(),
                                       weight=weight.detach().contiguous().clone(),
                                       eps=float(module.variance_epsilon))

                def save_norm_replay(_module, _args, stock):
                    from radiance_norm17_screen import fixed_row
                    if not norm_inputs or len(stock) != 2:
                        raise ValueError("missing normalization replay operands or output")
                    hidden, residual, weight, eps = (norm_inputs[name]
                                                     for name in ("hidden", "residual", "weight", "eps"))
                    fixed, added = fixed_row(hidden, residual, weight, eps, True)
                    single, single_added = fixed_row(hidden[mlp_row:mlp_row + 1],
                                                     residual[mlp_row:mlp_row + 1], weight, eps, True)
                    values = {"hidden": hidden[mlp_row], "residual": residual[mlp_row], "weight": weight,
                              "stock_hidden": stock[0][mlp_row], "stock_residual": stock[1][mlp_row],
                              "fixed_hidden": fixed[mlp_row], "fixed_residual": added[mlp_row],
                              "single_hidden": single[0], "single_residual": single_added[0]}
                    if sum(t.numel() * t.element_size() for t in values.values()) > 1024 * 1024:
                        raise ValueError("layer-five operand capture exceeds its size bound")
                    rank = torch.distributed.get_rank()
                    path = Path(f"/ie026-capture/later-layer5-norm-p14-rank{rank}.pt")
                    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as out:
                        torch.save({"rank": rank, "position": 14, "packet": mlp_packet, "eps": eps,
                                    "values": {k: t.detach().cpu().contiguous() for k, t in values.items()}}, out)

                norm5 = decoder5.post_attention_layernorm
                stack.callback(norm5.register_forward_pre_hook(save_norm_inputs, with_kwargs=True).remove)
                stack.callback(norm5.register_forward_hook(save_norm_replay).remove)

'''


def attention_contract(frozen):
    results = {}
    for rank in (0, 1):
        name = f"later-layer7-p13-rank{rank}.json"
        serial, verifier = [json.loads((frozen / "capture" / mode / name).read_bytes())
                            for mode in ("control", "mtp")]
        if (any(item["rank"] != rank or item["position"] != 13 for item in (serial, verifier))
                or serial["packet"] != [13] or verifier["packet"] != [12, 13, 14, 15]):
            raise ValueError("incorrect layer-seven attention owner")
        left, right = serial["stages"], verifier["stages"]
        a, b = left["core"], right["core"]
        if (left["qkv"] != right["qkv"] or a["inputs"][0] != b["inputs"][0]
                or a["logical_cache"] != b["logical_cache"] or a["output"] == b["output"]
                or a["output"] != b["paged_shadow"]):
            raise ValueError("layer-seven shadow is not authenticated")
        results[rank] = {k: right[k] for k in ("qkv", "core")}
    return results


def stage(raw, role, contract):
    if sha256(raw).hexdigest() != SOURCE[role]:
        raise ValueError("later split-probe source drift")
    anchor = '                layer5_sites = (("norm", decoder5.post_attention_layernorm),'
    source = replace(raw.decode(), anchor, NORM_HOOK + anchor)
    if role == "mtp":
        start = source.index("\ndef observe_successor_attention(")
        stop = source.index("\ndef observe_layer_eleven_attention(", start)
        anchor = '                    return replacement\n                if site == "output":'
        helper = replace(source[start:stop], anchor, '''                    expected = VERIFIED_LAYER7_SHADOW[rank]
                    if shadow != expected:
                        raise ValueError("layer-seven causal operands or paged output changed")
                    focal = digest(replacement[0])
                    remaining = digest(output[2:])
                    replacement[1].copy_(result.reshape_as(output)[1])
                    if digest(replacement[0]) != focal or digest(replacement[2:]) != remaining:
                        raise ValueError("layer-seven causal replay changed unowned rows")
                    shadow["core"]["applied"] = {
                        "output": fingerprints(replacement, [1]), "unowned_rows_exact": True,
                    }
                    return replacement
                if site == "output":''')
        source = source[:start] + helper.replace("VERIFIED_LAYER7_SHADOW[rank]", repr(contract) + "[rank]", 1) + source[stop:]
    compile(source, "<Qwen3.8 later norm and attention diagnostic>", "exec")
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("role", choices=SOURCE)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    print(stage(args.source.read_bytes(), args.role, attention_contract(args.reference)), end="")
