"""Grade a producer-only intervention without substituting old descendant references."""

import argparse
from io import BytesIO
import json
from pathlib import Path

import torch

from assess_grouped_hc_down_exact import private_bytes
from assess_heldout_dictionary_gdn import inspect_case
from assess_heldout_dictionary_gdn_candidate import fingerprint
from assess_heldout_dictionary_ple_candidate import assessed_placements
from assess_successor_stock_holdout import read
from replay_qkvz_family import sha


def read_state(observer, rank, step, slot):
    name = observer / f"dictionary-gdn4-state-rank-{rank}-step-{step:03}"
    meta = read(name.with_suffix(".json"))
    frame = torch.load(BytesIO(private_bytes(name.with_suffix(".pt"), 2 * 1024**2)),
                       map_location="cpu", weights_only=True)
    offset = meta["accepted"] - 1
    history = frame["history"][:, offset:offset + 3]
    if ((meta["rank"], meta["step"], meta["slot"]) != (rank, step, slot) or not 0 <= offset < 4
            or sha(history) != meta["history_sha256"] or sha(frame["recurrent"]) != meta["recurrent_sha256"]):
        raise ValueError("producer trial state receipt does not match its owner or saved bytes")
    return history, frame["recurrent"]


def read_writer(observer, rank, step, slot):
    packet = read(observer / f"packet-rank-{rank}-step-{step:03}.json")
    owner = packet["owners"][slot]
    stem = observer / f"dictionary-qsa3-cache-rank-{rank}-step-{step:03}"
    consumer = read(stem.with_suffix(".json"))["selected"][0]
    frame = torch.load(BytesIO(private_bytes(stem.with_suffix(".pt"), 1024**2)),
                       map_location="cpu", weights_only=True)[0]
    index = consumer["logical"].index(45)
    page = consumer["physical_pages"][index]
    if any(sha(frame[k]) != consumer["hashes"][k] for k in ("key", "value")):
        raise ValueError("token-45 reader payload does not match its receipt")
    key, value = sha(frame["key"][index]), sha(frame["value"][index])
    ledger = read(observer / f"dictionary-qsa3-writers-rank-{rank}.json")
    matched = []
    for record in ledger:
        if record["step"] >= step:
            continue
        writer_packet = read(observer / f"packet-rank-{rank}-step-{record['step']:03}.json")
        for item in record["writers"]:
            if item["physical_page"] == page and writer_packet["owners"][item["owner"]] == owner:
                matched.append((record["step"], item))
    writer_step, row = max(matched, key=lambda item: item[0])
    if (row["logical"], row["key_sha256"], row["value_sha256"]) != (45, key, value):
        raise ValueError("later QSA consumer did not link to the position-45 writer")
    operands = read(observer / f"dictionary-qsa3-writer-operands-rank-{rank}.json")[str(writer_step)]
    sites = {site: rows[str(row["row"])] for site, rows in operands.items() if str(row["row"]) in rows}
    if sites.get("qsa.raw-qkv") != row["qkv_sha256"]:
        raise ValueError("producer trace is not attached to the cache writer")
    return writer_step, row, sites


def diff_words(a, b):
    fmt = {torch.bfloat16: torch.int16, torch.float32: torch.int32}[a.dtype]
    return int((a.contiguous().view(fmt) != b.contiguous().view(fmt)).count_nonzero())


def assess(root, control):
    old, new = (path / "panel-1/observer" for path in (control, root))
    original, original_roles = assessed_placements(old)
    observed, observed_roles = assessed_placements(new)
    for a, b in zip(original_roles, observed_roles, strict=True):
        if any(a[key] != b[key] for key in ("control_step", "slot", "rows")):
            raise ValueError("producer intervention changed frozen verifier placement roles")
    for phase in ("before", "after"):
        name = f"panel-1/off-{phase}-positions.json"
        if (root / name).read_bytes() != (control / name).read_bytes():
            raise ValueError("producer candidate changed an observer-off waveform")
    stream = read(root / "restored-stream.json")
    if not (stream["done"] and stream["content_chunks"] and stream["finish_events"]):
        raise ValueError("producer trial did not restore the original endpoint")
    cell = read(new / "gdn2-token45.manifest")
    result = {}
    for rank in (0, 1):
        solo_history, solo_recurrent = read_state(new, rank, *observed[0][:2])
        records = []
        solo_writer = read_writer(new, rank, *observed[0][:2])
        solo_logits = read(new / f"target-verifier-rank-{rank}-step-{observed[0][0]:03}.json")
        for base, live in zip(original, observed, strict=True):
            step, slot, rows = live
            original_gdn, live_gdn = (inspect_case(folder, rank, *layout)
                                      for folder, layout in ((old, base), (new, live)))
            if any(original_gdn[key] != live_gdn[key] for key in ("opening", "sites")):
                raise ValueError("producer intervention changed a pre-block-two verifier boundary")
            state_exact = original_gdn["state"] == live_gdn["state"]
            if not state_exact and (len(records) < 2 or any(
                a != live_gdn["state"][key] for key, a in original_gdn["state"].items() if key != "indices"
            )):
                raise ValueError("producer intervention changed an unexpected native block-zero state field")
            old_writer = read_writer(old, rank, *base[:2])
            writer_step, writer, sites = read_writer(new, rank, step, slot)
            if any(sites[key] != old_writer[2][key] for key in ("gdn0.producer_qkvz_input", "gdn0.qkvz_raw",
                    "gdn0.ba_raw", "gdn.producer_qkvz_input", "gdn.qkvz_stock", "gdn.ba_raw")):
                raise ValueError("producer intervention did not reproduce frozen raw operands and stock result")
            path = new / f"dictionary-token45-producer-apply-step-{writer_step:03}.json"
            if rows == 8 and rank == 1:
                variant, = [v for v in cell["variants"] if v["slot"] == writer["owner"]]
                if read(path) != dict(step=writer_step, row=writer["row"], slot=writer["owner"], position=45,
                                      index=variant["index"], exact_sha256=variant["exact_sha256"],
                                      peers_and_z_exact=True):
                    raise ValueError("producer trial did not prove the exact one-word and peer controls")
            elif rank == 1 and path.exists():
                raise ValueError("producer intervention touched a solo arm")
            old_history, old_recurrent = read_state(old, rank, *base[:2])
            history, recurrent = read_state(new, rank, step, slot)
            logits = read(new / f"target-verifier-rank-{rank}-step-{step:03}.json")
            records.append(dict(
                step=step, slot=slot, rows=rows, writer_step=writer_step, writer_row=writer["row"],
                frozen_block_zero_coordinates_exact=state_exact,
                producer_sites_changed_from_stock=[name for name in sites if sites[name] != old_writer[2].get(name)],
                producer_sites_differ_from_solo=[name for name in sites if sites[name] != solo_writer[2].get(name)],
                token45_kv_changed_from_stock=[k for k in ("key_sha256", "value_sha256") if writer[k] != old_writer[1][k]],
                token45_kv_different_from_solo=[k for k in ("key_sha256", "value_sha256") if writer[k] != solo_writer[1][k]],
                block4_history_words_different_from_stock=diff_words(history, old_history),
                block4_history_words_different_from_solo=diff_words(history, solo_history),
                block4_recurrent_words_different_from_stock=diff_words(recurrent, old_recurrent),
                block4_recurrent_words_different_from_solo=diff_words(recurrent, solo_recurrent),
                raw_logits_exact=logits["hashes"]["target_logits"] == solo_logits["hashes"]["target_logits"],
                accepted_wire_exact=all(logits[k] == solo_logits[k]
                                        for k in ("accepted_wire_hmac", "sampled_count", "rejected_count")),
                block4_exit_exact=fingerprint(new, rank, step, slot, "exit.04.block")
                == fingerprint(new, rank, *observed[0][:2], "exit.04.block"),
            ))
        result[rank] = records
    return dict(ranks=result, restored_stream=stream, observer_off_positions_exact=True,
                dependent_old_references_applied=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("control", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(assess(args.root, args.control), indent=2))
