"""Check stock GDN convolution placement invariance on private state."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from assess_gdn29_packed_reference import PLACEMENTS, error_envelope, load_frame
from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
from replay_qkvz_family import SECTIONS, checkpoint_weight, differing, sha


def convolution_weight(checkpoint, rank, layer=30):
    name = f"model.language_model.layers.{layer}.linear_attn.conv1d.weight"
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(checkpoint / index[name], framework="pt", device="cpu") as source:
        weight = source.get_slice(name)
        if weight.get_shape() != [8192, 1, 4]:
            raise ValueError(f"unexpected layer-{layer} convolution checkpoint layout")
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



def screen_checkpoint53(observer, checkpoint, rank):
    """Run matched native convolution counterfactuals with private verifier operands."""
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update

    if torch.cuda.device_count() != 2:
        raise ValueError("expected the two original verifier devices")
    torch.cuda.set_device(rank)
    qkvz_weight = checkpoint_weight(checkpoint, rank, 2)
    conv_cpu = convolution_weight(checkpoint, rank, 2)
    weights = conv_cpu.cuda()
    packed, history, trace = {}, {}, {}
    for rows, start in PLACEMENTS:
        meta, _, _ = load_frame(observer, rank, rows, start, qkvz_weight, 2)
        step = meta["step"]
        capture = observer / f"gdn2-qkvz-rank-{rank}-m{rows}-start{start}.pt"
        packed[rows, start] = torch.load(capture, map_location="cpu", weights_only=True)["stock"]
        suffix = f"rank-{rank}-step-{step:03}.json"
        state = json.loads((observer / f"gdn-{suffix}").read_text())
        receipt, = state["states"]
        path = observer / f"gdn2-history-rank-{rank}-step-{step:03}.pt"
        if path.is_symlink() or path.stat().st_mode & 0o077 or path.stat().st_size > 64 * 1024:
            raise ValueError("unbounded or non-private verifier history")
        full = torch.load(path, map_location="cpu", weights_only=True)
        begin, end = receipt["history_window"]
        if (state["layer"], state["rank"], state["step"], state["focal_computed"],
                receipt["accepted_tokens"], begin, end) != (2, rank, step, 53, 3, 2, 5):
            raise ValueError("unexpected verifier history identity")
        if (full.shape != (4096, 6) or full.dtype != torch.bfloat16
                or sha(full[:, begin:end]) != receipt["convolution_sha256"]):
            raise ValueError("raw verifier history differs from its native receipt")
        key = rows, start
        history[key] = full
        trace[key] = json.loads((observer / f"target-layer-{suffix}").read_text())["sites"]["gdn.conv"]

    solo_input = packed[4, 0][:, :4096].contiguous()
    solo_history = history[4, 0]
    canonical, _ = certify_tiled_fp64_bf16_projection(
        load_frame(observer, rank, 4, 0, qkvz_weight, 2)[1], qkvz_weight
    )
    canonical = canonical[:, :4096].contiguous()

    def native(rows, start, qkv, carried, *, accepted=3):
        slot = start // 4
        source = packed[rows, start][:, :4096].clone()
        source[start:start + 4].copy_(qkv)
        x = torch.empty_strided((rows, 4096), (6144, 1), dtype=torch.bfloat16, device="cuda")
        x.copy_(source)
        # Compact slots preserve logical placement. The uncaptured peer history is
        # a fixed synthetic control shared by every arm of a placement.
        state = torch.zeros((3, 6, 4096), dtype=torch.bfloat16, device="cuda").transpose(1, 2)
        state[2 - slot].copy_(solo_history.flip((0,)))
        state[slot + 1].copy_(carried)
        owners = rows // 4
        accepted_counts = [3] * owners
        accepted_counts[slot] = accepted
        output = causal_conv1d_update(
            x, state, weights, None, "silu",
            conv_state_indices=torch.arange(1, owners + 1, dtype=torch.int32, device="cuda"),
            num_accepted_tokens=torch.tensor(accepted_counts, dtype=torch.int32, device="cuda"),
            query_start_loc=torch.arange(0, rows + 1, 4, dtype=torch.int32, device="cuda"),
            max_query_len=4, validate_data=False,
        ).cpu()
        if bool(torch.count_nonzero(state[0])):
            raise ValueError("native convolution modified the null state slot")
        return output[start:start + 4], output[4 - start:8 - start], state[2 - slot].cpu()

    solo, _, _ = native(4, 0, solo_input, solo_history)
    canonical_solo, _, _ = native(4, 0, canonical, solo_history)
    if [sha(row) for row in solo] != trace[4, 0]:
        raise ValueError("isolated M4 convolution failed live output fidelity")
    result = []
    for rows, start in PLACEMENTS[1:]:
        stock_input = packed[rows, start][start:start + 4, :4096]
        stock_history = history[rows, start]
        stock, peer, peer_state = native(rows, start, stock_input, stock_history)
        if [sha(row) for row in stock] != trace[rows, start]:
            raise ValueError("isolated M8 convolution failed live output fidelity")
        arms = {}
        for label, qkv, state, reference, accepted in (
            ("stock", stock_input, stock_history, solo, 3),
            ("qkv_only", solo_input, stock_history, solo, 3),
            ("history_only", stock_input, solo_history, solo, 3),
            ("joint", solo_input, solo_history, solo, 3),
            ("canonical_qkv_only", canonical, stock_history, canonical_solo, 3),
            ("canonical_joint", canonical, solo_history, canonical_solo, 3),
            ("wrong_history_position", solo_input, solo_history, solo, 2),
            ("stale_history", solo_input, torch.roll(solo_history, 1, dims=1), solo, 3),
        ):
            focal, observed_peer, observed_state = native(rows, start, qkv, state, accepted=accepted)
            if differing(peer, observed_peer) or differing(peer_state, observed_state):
                raise ValueError(f"convolution counterfactual changed the fixed peer: {label}")
            arms[label] = [differing(x, y) for x, y in zip(focal, reference, strict=True)]
        if (any(arms["joint"]) or any(arms["canonical_joint"])
                or not any(arms["wrong_history_position"]) or not any(arms["stale_history"])):
            raise ValueError("native joint parity or negative control failed")
        result.append({"rows": rows, "focal_start": start, "stock_exact": True, "peer_exact": True,
                       "output_word_differences": arms})
    return {"rank": rank, "checkpoint": 53, "weight_sha256": sha(conv_cpu),
            "canonical_solo_vs_stock_solo": differing(canonical_solo, solo), "placements": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observer", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--rank", type=int, choices=(0, 1), required=True)
    parser.add_argument("--stock-receipt", type=Path, help="check rounded-product predictions on CPU")
    parser.add_argument("--raw-output", type=Path)
    parser.add_argument("--checkpoint53", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with torch.inference_mode():
        if args.checkpoint53:
            result = screen_checkpoint53(args.observer, args.checkpoint, args.rank)
        elif args.stock_receipt:
            result = check_rounded_products(args.observer, args.checkpoint, args.rank,
                                            json.loads(args.stock_receipt.read_text()), args.raw_output)
        else:
            result = screen(args.observer, args.checkpoint, args.rank, args.raw_output)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
