"""Apply the verified FP64-rounded Gemma norm output to one serial witness row."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from stage_qwen38_holdout_recurrent import replace

SOURCE = "70a3fd698bbf68079c657fdab254fde3d4fe0ba58d5686ed6535d212a3c81682"


def contract(receipt):
    results = {}
    for row in receipt["normalization_shadow"]:
        rank = row["rank"]
        if (rank not in (0, 1) or rank in results or row["position"] != 14
                or not row["pre_forward_operands_exact"] or row["stock_hidden_difference_words"] != 1
                or row["fixed_row"]["mtp"]["stock_vs_fp64_words"] != 0
                or any(value["fixed_vs_fp64_words"] != 0 or value["single_vs_fp64_words"] != 0
                       or value["fixed_vs_single_words"] != 0 or not value["fixed_residual_exact"]
                       for value in row["fixed_row"].values())):
            raise ValueError("unverified canonical normalization reference")
        results[rank] = row
    if set(results) != {0, 1}:
        raise ValueError("normalization contract requires two ranks")
    return results


def stage(raw, reference):
    if sha256(raw).hexdigest() != SOURCE:
        raise ValueError("pre-forward normalization observer source drift")
    anchor = '                norm5 = decoder5.post_attention_layernorm\n'
    source = replace(raw.decode(), anchor, '''                    expected = VERIFIED_LATER_NORM[rank]
                    if (mlp_packet != [14] or mlp_row != 0 or eps != expected["epsilon"]
                            or {key: digest(values[key]) for key in ("hidden", "residual", "weight")}
                            != expected["operand_sha256"]
                            or digest(stock[0][0]) != expected["stock_hidden_sha256"]["control"]
                            or digest(stock[1][0]) != expected["canonical_residual_sha256"]
                            or digest(fixed[0]) != expected["canonical_hidden_sha256"]
                            or digest(single[0]) != expected["canonical_hidden_sha256"]
                            or not torch.equal(added, stock[1]) or not torch.equal(single_added, stock[1])):
                        raise ValueError("later canonical normalization missed its verified operands or output")
                    return fixed, stock[1]

''' + anchor)
    source = source.replace("VERIFIED_LATER_NORM[rank]", repr(reference) + "[rank]", 1)
    compile(source, "<Qwen3.8 guarded later normalization apply>", "exec")
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    print(stage(args.source.read_bytes(), contract(json.loads(args.reference.read_bytes()))), end="")
