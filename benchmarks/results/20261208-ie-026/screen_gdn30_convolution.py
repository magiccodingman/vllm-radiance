"""Check stock GDN convolution placement invariance on private state."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from assess_gdn29_packed_reference import PLACEMENTS, error_envelope, load_frame
from replay_qkvz_family import SECTIONS, checkpoint_weight, differing, sha


def convolution_weight(checkpoint, rank):
    name = "model.language_model.layers.30.linear_attn.conv1d.weight"
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(checkpoint / index[name], framework="pt", device="cpu") as source:
        weight = source.get_slice(name)
        if weight.get_shape() != [8192, 1, 4]:
            raise ValueError("unexpected layer-30 convolution checkpoint layout")
        shards = []
        for _, start, width in SECTIONS[:3]:
            first = start + rank * (width // 2)
            shards.append(weight[first:first + width // 2, 0, :])
        result = torch.cat(shards)
    if result.shape != (4096, 4) or result.dtype != torch.bfloat16:
        raise ValueError("unexpected rank-local convolution weight")
    return result


def screen(observer, checkpoint, rank, raw_output=None):
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update

    packed_weight = checkpoint_weight(checkpoint, rank, 29)
    conv_cpu = convolution_weight(checkpoint, rank)
    weight = conv_cpu.to("cuda")
    local = {}
    for rows, start in PLACEMENTS:
        load_frame(observer, rank, rows, start, packed_weight)
        name = f"gdn29-qkvz-rank-{rank}-m{rows}-start{start}.pt"
        values = torch.load(observer / name, map_location="cpu", weights_only=True)["stock"]
        local[rows, start] = values[:, :4096].contiguous()
    focal = local[4, 0]
    peer = local[8, 0][4:]
    result = []
    history = torch.cat((focal, focal[:2])).T.contiguous()
    for accepted in (1, 2, 4):
        # The accepted count picks the three retained predecessor samples.
        offset = accepted - 1
        serial = torch.cat((history[:, offset:offset+3].T, focal)).double()
        windows = serial.unfold(0, 4, 1)
        reduced = (windows * conv_cpu.double()).sum(dim=-1)
        oracle = torch.nn.functional.silu(reduced).to(torch.bfloat16).contiguous()
        expected_state = torch.cat((history[:, accepted:accepted+2], focal.T), dim=1)
        for dim_first in (True, False):
            for placement in (0, 1, 2):
                starts = (0, 4) if placement == 0 else (0, 4, 8)
                slot = 1 if placement == 2 else 0
                tokens = focal if placement == 0 else torch.cat(
                    (focal, peer) if slot == 0 else (peer, focal)
                )
                state = torch.zeros((3, 4096, 6), dtype=torch.bfloat16, device="cuda") if dim_first else (
                    torch.zeros((3, 6, 4096), dtype=torch.bfloat16, device="cuda").transpose(1, 2)
                )
                state[slot+1].copy_(history)
                state[2-slot].copy_(torch.flip(history, (0,)))
                # Slot zero is the installed kernel's null block.
                x = torch.empty_strided(tokens.shape, (6144, 1), dtype=tokens.dtype, device="cuda")
                x.copy_(tokens)
                output = causal_conv1d_update(
                    x, state, weight, None, "silu",
                    conv_state_indices=torch.arange(1, len(starts), dtype=torch.int32, device="cuda"),
                    num_accepted_tokens=torch.full((len(starts)-1,), accepted, dtype=torch.int32,
                                                   device="cuda"),
                    query_start_loc=torch.tensor(starts, dtype=torch.int32, device="cuda"),
                    max_query_len=4, validate_data=False,
                )[slot*4:slot*4+4].cpu().contiguous()
                final_state = state[slot+1].cpu().contiguous()
                if bool(torch.count_nonzero(state[0])):
                    raise ValueError("the unused null convolution state was modified")
                if placement == 0:
                    solo_output, solo_state = output, final_state
                    if raw_output is not None and dim_first:
                        with (raw_output / f"rank-{rank}-accepted-{accepted}.pt").open("xb") as stream:
                            torch.save(output, stream)
                result.append({"accepted": accepted, "dim_first": dim_first, "placement": placement,
                               "output_sha256": sha(output), "state_sha256": sha(final_state),
                               "reference_output_mismatch_words": differing(output, oracle),
                               "reference_state_mismatch_words": differing(final_state, expected_state),
                               "reference_error": error_envelope(output, oracle),
                               "output_words_different": differing(output, solo_output),
                               "state_words_different": differing(final_state, solo_state)})
    return {"rank": rank, "activation_origin_layer": 29, "weight_layer": 30,
            "weight_sha256": sha(conv_cpu), "witness": "archived outputs and constructed history",
            "placements": result}


def check_rounded_products(observer, checkpoint, rank, receipt, raw_output=None):
    packed_weight = checkpoint_weight(checkpoint, rank, 29)
    load_frame(observer, rank, 4, 0, packed_weight)
    focal = torch.load(observer / f"gdn29-qkvz-rank-{rank}-m4-start0.pt",
                       map_location="cpu", weights_only=True)["stock"][:, :4096].contiguous()
    weight = convolution_weight(checkpoint, rank)
    observed = next(row for row in receipt["ranks"] if row["rank"] == rank)
    if observed["weight_sha256"] != sha(weight):
        raise ValueError("stock receipt used another convolution weight")
    history = torch.cat((focal, focal[:2]))
    results = {}
    for accepted in (1, 2, 4):
        offset = accepted - 1
        windows = torch.cat((history[offset:offset+3], focal)).unfold(0, 4, 1)
        product = (windows.float() * weight.float()).to(torch.bfloat16).float()
        acc = product[..., 0] + product[..., 1]
        acc = acc + product[..., 2]
        acc = acc + product[..., 3]
        direct = (acc / (1 + torch.exp(-acc))).to(torch.bfloat16)
        exp2 = (acc / (1 + torch.exp2(-acc * 1.4426950408889634))).to(torch.bfloat16)
        expected = {row["output_sha256"] for row in observed["placements"]
                    if row["accepted"] == accepted}
        if len(expected) != 1:
            raise ValueError("stock output disagrees across tested placements")
        expected, = expected
        row = {"stock_sha256": expected, "fp32_exp_exact": sha(direct) == expected,
               "fp32_exp2_exact": sha(exp2) == expected}
        if raw_output is not None:
            native = torch.load(raw_output / f"rank-{rank}-accepted-{accepted}.pt",
                                map_location="cpu", weights_only=True)
            if native.shape != (4, 4096) or native.dtype != torch.bfloat16 or sha(native) != expected:
                raise ValueError("raw native output disagrees with sealed stock receipt")
            row["rounded_product_fp32_exp"] = {"mismatch_words": differing(native, direct),
                                               **error_envelope(native, direct)}
            row["rounded_product_fp32_exp2"] = {"mismatch_words": differing(native, exp2),
                                                **error_envelope(native, exp2)}
        results[accepted] = row
    return {"rank": rank, "rounded_products": results}



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observer", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--rank", type=int, choices=(0, 1), required=True)
    parser.add_argument("--stock-receipt", type=Path, help="check rounded-product predictions on CPU")
    parser.add_argument("--raw-output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with torch.inference_mode():
        if args.stock_receipt:
            result = check_rounded_products(args.observer, args.checkpoint, args.rank,
                                            json.loads(args.stock_receipt.read_text()), args.raw_output)
        else:
            result = screen(args.observer, args.checkpoint, args.rank, args.raw_output)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
