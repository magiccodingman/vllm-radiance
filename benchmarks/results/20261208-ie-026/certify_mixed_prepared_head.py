"""Certify the captured focal head row under a repeated mixed stock placement."""

import argparse
import json
from io import BytesIO
from pathlib import Path

from safetensors import safe_open
import torch

from assess_first_decode_boundaries import read
from assess_grouped_hc_down_exact import private_bytes
from replay_lm_head_reference import certify_head_pair, sha


def certify(run, checkpoint, authority):
    if (run / "exit-status.txt").read_text().strip() != "0":
        raise ValueError("Passive mixed capture did not reach normal restoration")
    stream = read(run / "restored-stream.json")
    if not stream["done"] or not stream["content_chunks"] or stream["finish_events"] != 1:
        raise ValueError("Passive mixed capture did not restore the original stream")
    root = run / "observer/forced-mode"
    bracket = read(root / "peer-bracket.json")
    if not bracket["before"] == bracket["prepared"] == bracket["after"]:
        raise ValueError("All passive stock phases must repeat both owners exactly")
    scored = read(run / "mode-results.json")
    focal, = [a for a in bracket["before"].values() if a["history_sha256"] == authority["history_sha256"]]
    peer, = [a for a in bracket["before"].values() if a["history_sha256"] == authority["peer_history_sha256"]]
    if scored != focal or focal["committed"] != 16 or peer["committed"] != 16:
        raise ValueError("Mixed capture lost the two sealed output histories")
    position = authority["position"]
    row, = [x for x in focal["rows"] if x["position"] == position]

    weight_name = "lm_head.weight"
    weight_map = read(checkpoint / "model.safetensors.index.json")["weight_map"]
    geometry = None
    ranks, stocks = {}, []
    with safe_open(checkpoint / weight_map[weight_name], framework="pt", device="cpu") as source:
        for rank in (0, 1):
            site = read(root / f"mixed-head-capture-rank-{rank}.json")
            measured = {key: site[key] for key in ("focal_start", "focal_positions", "native_rows")}
            if (site["position"] != position or position not in measured["focal_positions"]
                    or len(measured["focal_positions"]) != row["native_rows_for_request"]
                    or measured["native_rows"] <= len(measured["focal_positions"])
                    or measured["native_rows"] != row["native_batch_rows"]
                    or measured["focal_start"] + measured["focal_positions"].index(position) != row["native_row_index"]):
                raise ValueError("Independent reference requires a genuinely mixed native target row")
            if geometry is not None and measured != geometry:
                raise ValueError("Rank-local mixed geometries differ")
            geometry = measured
            path = root / f"mixed-head-operands-rank-{rank}.pt"
            frame = torch.load(BytesIO(private_bytes(path, 512 * 1024)), weights_only=True, map_location="cpu")
            if (sha(frame["hidden"]) != site["input_sha256"] or sha(frame["local"]) != site["local_sha256"]
                    or frame["weight_sha256"] != site["weight_sha256"]
                    or site["weight_sha256"] != authority["ranks"][str(rank)]["weight_sha256"]):
                raise ValueError("Mixed rank-local operands do not match capture and checkpoint authority")
            _, ranks[rank] = certify_head_pair(source.get_slice(weight_name), rank, frame, frame)
            stocks.append(frame["local"].flatten())
    if sha(torch.cat(stocks)[:authority["vocab_size"]]) != row["sha256"]:
        raise ValueError("Mixed shards do not reconstruct the frozen pre-sampling logits")
    return dict(run=run.name, history_sha256=focal["history_sha256"], peer_history_sha256=peer["history_sha256"],
                position=position, vocab_size=authority["vocab_size"], ranks=ranks, paired_geometry=geometry,
                stock_focal=focal, stock_peer=peer, rank_assembly_matches_raw_logits=True, restored_stream=stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("authority", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(certify(args.run, args.checkpoint, read(args.authority)), indent=2))
