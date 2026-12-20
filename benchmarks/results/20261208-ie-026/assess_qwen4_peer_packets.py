from collections import Counter
from hashlib import sha256
import hmac
import json
from pathlib import Path
import sys

tail_predecessor = None
trace_layer_28 = False
trace_gdn_28 = False
if len(sys.argv) >= 4 and sys.argv[-2] in ("--exits-26-31", "--boundary-28", "--gdn-28"):
    trace_gdn_28 = sys.argv[-2] == "--gdn-28"
    trace_layer_28 = trace_gdn_28 or sys.argv[-2] == "--boundary-28"
    tail_predecessor = Path(sys.argv[-1])
    del sys.argv[-2:]
root = Path(sys.argv[1])
late_resident_exits = (root / "observer" / "target-resident-exits-28-30").is_file()
trace_layer29 = (root / "observer" / "target-resident-layer29-boundary").is_file()
trace_gdn29 = (root / "observer" / "target-gdn29-passive").is_file()
replay_gdn29 = (root / "observer" / "target-gdn29-qkvz-replay").is_file()
trace_exit30_after_gdn29 = (root / "observer" / "target-resident-exit30-after-gdn29").is_file()
replay_gdn30 = (root / "observer" / "target-gdn30-qkvz-replay").is_file()
trace_layer30 = (root / "observer" / "target-resident-layer30-boundary").is_file()
trace_gdn30 = (root / "observer" / "target-gdn30-passive").is_file()
gdn30_projection_only = (root / "observer" / "target-gdn30-projection-only").is_file()
if gdn30_projection_only and not trace_gdn30:
    raise ValueError("GDN 30 projection-only mode requires the passive trace")
if trace_gdn30 and not trace_layer30:
    raise ValueError("GDN 30 trace requires the layer-30 boundary receipts")
if trace_layer30 and not trace_exit30_after_gdn29:
    raise ValueError("layer-30 boundaries require the layer-30 exit receipt")
if trace_exit30_after_gdn29 and not (trace_layer29 and replay_gdn29):
    raise ValueError("layer-30 exit requires the pinned layer-29 replay")

if replay_gdn29 and (not trace_gdn29 or tail_predecessor is None
                    or not (tail_predecessor / "observer" / "target-gdn29-passive").is_file()
                    or (tail_predecessor / "observer" / "target-gdn29-qkvz-replay").is_file()):
    raise ValueError("Layer 29 replay requires the passive checkpoint")

if trace_gdn29 and not trace_layer29:
    raise ValueError("Passive GDN 29 trace requires the archived layer-29 boundary")
if trace_layer29 and not late_resident_exits:
    raise ValueError("Layer 29 boundary requires the resident late-exit panel")
if late_resident_exits and not trace_gdn_28:
    raise ValueError("Late resident exits require the archived layer 28 replay assessor")
paths = [root / f'{name}.json' for name in ('off-before', 'on', 'off-after')]
wires = [json.loads(path.read_text()) for path in paths]
assert all(wire['stable_solo'] for wire in wires)
files = sorted((root / 'observer').glob('packet-rank-*.json'))
ranks = [{}, {}]
for file in files:
    record = json.loads(file.read_text())
    rank = record.pop('rank')
    assert rank in (0, 1) and record['step'] not in ranks[rank]
    ranks[rank][record['step']] = record
assert set(ranks[0]) == set(ranks[1]) == set(range(len(ranks[0])))
assert ranks[0], 'No device packet receipts'
rank_match = True
same_slots = True
groups = Counter()
shapes = Counter()
single, paired = set(), set()
for step, row in ranks[0].items():
    other = ranks[1][step]
    same_slots &= row['cache_slots'] == other['cache_slots']
    rank_match &= all(row[key] == other[key] for key in row if key != 'cache_slots')
    assert row['graph_mode'] == 'NONE' and row['status'] == 'host_fixed_width'
    starts = row['query_starts']
    assert starts[0] == 0 and starts[-1] == row['real_rows'] == row['padded_rows']
    assert len(row['owners']) == len(set(row['owners'])) == len(starts)-1
    groups[len(row['cache_slots'])] += 1
    shapes[str(tuple(row['proposed_drafts']))] += 1
    for owner_index, (start, end) in enumerate(zip(starts, starts[1:])):
        positions = tuple(row['positions'][start:end])
        assert positions == tuple(range(positions[0], positions[0]+len(positions)))
        assert end-start == row['proposed_drafts'][owner_index]+1
        item = (positions, row['input_hmac'][owner_index])
        (single if len(row['owners']) == 1 else paired).add(item)
assert rank_match
field_matches = {}
for name, wire in zip(('on', 'off-after'), wires[1:], strict=True):
    field_matches[name] = {
        wave: {task: {field: value == wires[0]['cases'][wave]['fields'][task][field]
                      for field, value in fields.items()}
               for task, fields in case['fields'].items()}
        for wave, case in wire['cases'].items()
    }
def assess_gdn(root, packets):
    files = sorted((root / "observer").glob("gdn-rank-*-step-*.json"))
    layer_index = 0
    if (root / "observer" / "target-gdn-thirteen").is_file():
        layer_index = 13
    elif (root / "observer" / "target-gdn-four").is_file():
        layer_index = 4
    elif (root / "observer" / "target-gdn-two").is_file():
        layer_index = 2
    if not files:
        if layer_index:
            raise ValueError(f"Missing required GDN state captures for layer {layer_index}")
        return None
    from itertools import product

    from qwen_r9700_lab.verifier_state_lineage import gdn_verifier_entry

    records = {}
    for path in files:
        state = json.loads(path.read_text())
        rank, step = state["rank"], state["step"]
        packet = packets[rank][step]
        key = rank, step
        owner_slots = state.get("owner_slots", list(range(state["owners"])))
        if (key in records or state["layer"] != layer_index or state["query_starts"] != packet["query_starts"]
                or state["owners"] != len(packet["owners"])
                or len(owner_slots) != len(state["states"]) or len(set(owner_slots)) != len(owner_slots)
                or any(not 0 <= slot < state["owners"] for slot in owner_slots)):
            raise ValueError("GDN consumer rows do not match the observed verifier packet")
        for row in state["states"]:
            offset = row["accepted_tokens"] - 1
            stop = offset + state["kernel_width"] - 1
            entry = gdn_verifier_entry(
                row["indices"], row["accepted_tokens"],
                slots=min(state["conv_slots"], state["recurrent_slots"]),
                kernel_width=state["kernel_width"],
                # The initial capture validated storage extent when draining.
                history_tokens=state.get("history_tokens", stop),
            )
            if row["history_window"] != [entry.convolution_token_start, entry.convolution_token_stop]:
                raise ValueError("captured convolution window did not match the kernel mapping")
        state["owner_slots"] = owner_slots
        records[key] = state
    if {step for rank, step in records if rank == 0} != {step for rank, step in records if rank == 1}:
        raise ValueError("GDN captures do not cover identical TP steps")

    matches = []
    for rank in (0, 1):
        by_signature = {}
        for (observed_rank, step), state in records.items():
            if observed_rank != rank:
                continue
            packet = packets[rank][step]
            starts = packet["query_starts"]
            for owner, row in zip(state["owner_slots"], state["states"], strict=True):
                positions = tuple(packet["positions"][starts[owner]:starts[owner + 1]])
                signature = (positions, packet["input_hmac"][owner], packet["computed_tokens_host"][owner])
                by_signature.setdefault(signature, [[], []])[state["owners"] - 1].append((step, owner, row))
        for (positions, _, computed_tokens), (solo, mixed) in by_signature.items():
            for a, b in product(solo, mixed):
                matches.append(dict(
                    rank=rank, positions=positions, computed_tokens=computed_tokens,
                    solo_step=a[0], solo_owner_slot=a[1], mixed_step=b[0], mixed_owner_slot=b[1],
                    accepted_tokens=[a[2]["accepted_tokens"], b[2]["accepted_tokens"]],
                    convolution_equal=a[2]["convolution_sha256"] == b[2]["convolution_sha256"],
                    recurrent_equal=a[2]["recurrent_sha256"] == b[2]["recurrent_sha256"],
                ))
    return dict(layer=layer_index, steps=len(records) // 2, matches=matches,
                storage_extent_recorded=all("history_tokens" in row for row in records.values()),
                bundle_sha256=sha256(b"".join(path.read_bytes() for path in files)).hexdigest())


def assess_first_proposals(root, packets):
    records = []
    binding = Counter()
    if not any("proposal_hmac" in packet for packet in packets[0].values()):
        return None
    key = bytes.fromhex((root / "observer-key").read_text())
    if len(key) != 32:
        raise ValueError("expected the private packet key")
    for step, packet in sorted(packets[0].items()):
        if "proposal_hmac" not in packet:
            continue
        for count, placeholder, device in zip(packet["proposed_drafts"], packet["proposal_hmac"],
                                              packet["draft_input_hmac"], strict=True):
            sentinel = hmac.new(key, json.dumps([-1] * count).encode(), sha256).hexdigest()
            if count and placeholder == sentinel:
                binding["scheduler_placeholder"] += 1
                if device == sentinel:
                    raise ValueError("Device verifier rows contain scheduler placeholders")
            elif placeholder == device:
                binding["scheduler_device_exact"] += 1
            else:
                raise ValueError("Scheduler proposal did not match device verifier draft rows")
        for slot, (start, end) in enumerate(zip(packet["query_starts"], packet["query_starts"][1:])):
            position = packet["computed_tokens_host"][slot]
            if position in (49, 58) and packet["positions"][start:end] == list(range(position, position + 4)):
                records.append((position, step, slot, len(packet["owners"]),
                                packet["seed_hmac"][slot], packet["draft_input_hmac"][slot]))
    comparisons = [
        dict(position=solo[0], solo_step=solo[1], paired_step=paired[1], paired_slot=paired[2],
             seed_exact=solo[4] == paired[4], draft_proposal_exact=solo[5] == paired[5])
        for solo in records if solo[3] == 1
        for paired in records if paired[3] == 2 and paired[0] == solo[0]
    ]
    return dict(scheduler_binding=binding, comparisons=comparisons)


def assess_draft_features(root, packets):
    files = sorted((root / "observer").glob("draft-feature-rank-*.json"))
    if not files:
        return None
    ranks = [{}, {}]
    for path in files:
        row = json.loads(path.read_text())
        rank, index = row["rank"], row["index"]
        if rank not in (0, 1) or index in ranks[rank] or len(row["features"]) < 2:
            raise ValueError("Invalid first-proposal feature receipt")
        ranks[rank][index] = row
    if any(set(rank) != set(range(8)) for rank in ranks):
        raise ValueError("Expected all eight first-proposal feature rows on both ranks")
    for index in range(8):
        if any(ranks[0][index][key] != ranks[1][index][key]
               for key in ("rows", "slot", "owners", "owner", "proposal_hmac")):
            raise ValueError("First-proposal ownership or selected draft differs between ranks")
    matches = []
    for rank, records in enumerate(ranks):
        steps = {}
        for index, row in records.items():
            first = []
            for step, packet in packets[rank].items():
                if row["owner"] not in packet["owners"]:
                    continue
                slot = packet["owners"].index(row["owner"])
                if packet["computed_tokens_host"][slot] == row["rows"]:
                    first.append((step, packet["draft_input_hmac"][slot]))
            if len(first) != 1 or first[0][1] != row["proposal_hmac"]:
                raise ValueError("Drafter proposal did not bind to its first device verifier packet")
            steps[index] = first[0][0]
        for solo in records.values():
            if solo["owners"] != 1:
                continue
            for paired in records.values():
                if paired["owners"] != 2 or paired["rows"] != solo["rows"]:
                    continue
                equal = [a == b for a, b in zip(solo["features"], paired["features"], strict=True)]
                matches.append(dict(
                    rank=rank, prompt_tokens=solo["rows"], solo_step=steps[solo["index"]],
                    paired_step=steps[paired["index"]], paired_prefill_slot=paired["slot"],
                    auxiliary_taps_equal=equal[:-1], combined_features_equal=equal[-1],
                    proposal_equal=solo["proposal_hmac"] == paired["proposal_hmac"],
                ))
    return dict(records_by_rank=list(map(len, ranks)), comparisons=matches,
                bundle_sha256=sha256(b"".join(path.read_bytes() for path in files)).hexdigest())


def assess_draft_query(root):
    files = sorted((root / "observer").glob("draft-query-rank-*.json"))
    if not files:
        return None
    required = {"input_ids", "positions", "output", "candidate_ids", "scores"}
    records = {}
    for path in files:
        row = json.loads(path.read_text())
        key = row["rank"], row["owner"]
        if key in records or set(row["hashes"]) != required:
            raise ValueError("Duplicate owner or incomplete first-query evidence")
        records[key] = row
    features = {}
    for path in sorted((root / "observer").glob("draft-feature-rank-*.json")):
        row = json.loads(path.read_text())
        key = row["rank"], row["owner"]
        if key in features:
            raise ValueError("Duplicate first-proposal feature owner")
        features[key] = row
    if len(records) != 16 or set(records) != set(features):
        raise ValueError("First-query and first-draft feature ownership differ")
    context = {}
    context_files = sorted((root / "observer").glob("draft-context-rank-*.json"))
    for path in context_files:
        row = json.loads(path.read_text())
        key = row["rank"], row["owner"]
        query = records[key]
        if (key in context or set(row["hashes"]) != {"keys", "values"}
                or any(row[k] != query[k] for k in ("prompt_tokens", "owners", "slot"))
                or row["positions"] != list(range(row["prompt_tokens"]))
                or not len(row["hashes"]["keys"]) == len(row["hashes"]["values"]) > 0):
            raise ValueError("Draft context write does not match the prompt-owned query")
        context[key] = row
    if context_files and set(context) != set(records):
        raise ValueError("Draft context comparison is missing a query owner")
    cache = {}
    cache_files = sorted((root / "observer").glob("draft-cache-rank-*.json"))
    for path in cache_files:
        row = json.loads(path.read_text())
        key = row["rank"], row["owner"]
        query = records[key]
        writer = context[key]["write_slots"]
        layers = row["layers"]
        if (key in cache or any(row[k] != query[k] for k in ("prompt_tokens", "owners", "slot"))
                or len(layers) != len(writer) or len(layers) != len(context[key]["hashes"]["keys"])):
            raise ValueError("Draft cache observation did not match the query owner and layer set")
        for entry, written in zip(layers, writer, strict=True):
            if (entry["slots"] != written or len(written) != row["prompt_tokens"]
                    or len(set(written)) != len(written) or entry["visible"] < row["prompt_tokens"]):
                raise ValueError("Draft query cache addresses do not match its observed writer slots")
        cache[key] = layers
    if cache_files and set(cache) != set(records):
        raise ValueError("Draft cache comparison is missing a query owner")
    layer_frames = {}
    layer_files = sorted((root / "observer").glob("draft-layer-rank-*.json"))
    detailed_layer_frames = True
    first_sites = (
        "embedding", "attention_conv", "qkv_projection", "attention_kernel_inputs",
        "attention_kernel_output", "attention_projected", "attention_finish",
        "mlp_conv", "mlp_projected", "layer_output",
    )
    projected_sites = (first_sites[0], "input_rmsnorm", "coefficient_projection", *first_sites[1:])
    scaled_sites = (*projected_sites[:2], "quantized_coefficient_input", *projected_sites[2:])
    for path in layer_files:
        row = json.loads(path.read_text())
        key = row["rank"], row["owner"]
        query = records[key]
        hashes = row["hashes"]
        names = tuple(site.rsplit("/", 1)[1] for site in hashes)
        coarse_sites = tuple(f"model.layers.{i}.self_attn.attn/layer_output" for i in range(40, 45))
        coarse = tuple(hashes) == coarse_sites
        if (key in layer_frames or any(row[k] != query[k] for k in ("prompt_tokens", "owners", "slot"))
                or (not coarse and names not in (
                    (*first_sites, *("layer_output",) * 4), (*projected_sites, *("layer_output",) * 4),
                    (*scaled_sites, *("layer_output",) * 4),
                ))):
            raise ValueError("Draft layer snapshot boundaries or query ownership differ")
        detailed_layer_frames &= not coarse
        layer_frames[key] = hashes
    if layer_files and set(layer_frames) != set(records):
        raise ValueError("Draft layer comparison is missing a query owner")
    scaled_mm = {}
    scaled_mm_files = sorted((root / "observer").glob("draft-scaled-mm-rank-*.json"))
    for path in scaled_mm_files:
        row = json.loads(path.read_text())
        for owner in row["owners"]:
            key = row["rank"], owner
            if (key in scaled_mm or key not in layer_frames
                    or row["dispatch"] not in {"wvSplitKQ", "torch._scaled_mm"}):
                raise ValueError("Invalid observed coefficient scaled-MM call")
            scaled_mm[key] = row
    if scaled_mm_files and set(scaled_mm) != set(records):
        raise ValueError("Coefficient projection is missing a focal query owner")
    replays = {}
    replay_files = sorted((root / "observer").glob("draft-replay-rank-*.json"))
    for path in replay_files:
        row = json.loads(path.read_text())
        key = row["rank"], row["owner"]
        site = next(name for name in layer_frames[key] if name.endswith("/coefficient_projection"))
        if (key in replays or key not in scaled_mm or set(row["outputs"]) != {"stock", "wv", "torch"}
                or [row["outputs"]["stock"]] != layer_frames[key][site]
                or any(row[field] != records[key][field] for field in ("prompt_tokens", "owners", "slot"))):
            raise ValueError("Fixed-row replay stock output or ownership does not match its live projection")
        replays[key] = row
    if replay_files and set(replays) != set(records):
        raise ValueError("Fixed-row replay is missing a focal query owner")
    substitutions = {}
    substitution_files = sorted((root / "observer").glob("draft-substitution-rank-*.json"))
    for path in substitution_files:
        row = json.loads(path.read_text())
        key = row["rank"], row["owner"]
        query = records[key]
        focal = layer_frames[key]
        def get(frames, stage):
            return next(value[0] for site, value in frames.items() if site.endswith("/" + stage))

        references = [frames for (rank, owner), frames in layer_frames.items()
                      if rank == row["rank"] and records[(rank, owner)]["owners"] == 1
                      and records[(rank, owner)]["prompt_tokens"] == 49]
        if (key in substitutions or query["prompt_tokens"] != 49 or query["owners"] != 2
                or query["slot"] != row["slot"] or not row["peer_output_unchanged"]
                or not row["matches_reference_input"] or len(references) != 2
                or row["focal_input_sha256"] != get(focal, "input_rmsnorm")
                or row["stock_output_sha256"] != get(focal, "coefficient_projection")
                or row["reference_input_sha256"] != row["focal_input_sha256"]
                or row["substituted_output_sha256"] != row["reference_output_sha256"]
                or row["substituted_output_sha256"] == row["stock_output_sha256"]
                or any(get(ref, "input_rmsnorm") != row["reference_input_sha256"]
                       or get(ref, "coefficient_projection") != row["reference_output_sha256"]
                       for ref in references)):
            raise ValueError("Coefficient substitution failed the focal ownership or exact stock anchor")
        substitutions[key] = row
    if substitution_files and len(substitutions) != 4:
        raise ValueError("Coefficient substitution requires both slots on both ranks")
    comparisons = []
    for key, solo in records.items():
        if solo["owners"] != 1:
            continue
        for peer_key, paired in records.items():
            if (paired["owners"] != 2 or paired["rank"] != solo["rank"]
                    or paired["prompt_tokens"] != solo["prompt_tokens"]):
                continue
            comparisons.append(dict(
                rank=solo["rank"], prompt_tokens=solo["prompt_tokens"], paired_slot=paired["slot"],
                equal={name: solo["hashes"][name] == paired["hashes"][name] for name in sorted(required)},
                proposal_equal=features[key]["proposal_hmac"] == features[peer_key]["proposal_hmac"],
            ))
            if context:
                comparisons[-1]["preinsert_kv_equal"] = {
                    name: [a == b for a, b in zip(context[key]["hashes"][name],
                                                 context[peer_key]["hashes"][name], strict=True)]
                    for name in ("keys", "values")
                }
            if cache:
                comparisons[-1]["stored_fp8_kv_equal"] = [
                    a["sha256"] == b["sha256"] for a, b in zip(cache[key], cache[peer_key], strict=True)
                ]
                comparisons[-1]["visible_lengths_equal"] = [
                    a["visible"] == b["visible"] for a, b in zip(cache[key], cache[peer_key], strict=True)
                ]
            if layer_frames:
                focal = layer_frames[key]
                other = layer_frames[peer_key]
                if list(focal) != list(other):
                    raise ValueError("Draft layer site order differs across the matched owners")
                equal = {site: focal[site] == other[site] for site in focal}
                comparisons[-1]["draft_layer_equal"] = equal
                comparisons[-1]["first_different_draft_layer_site"] = next(
                    (site for site, exact in equal.items() if not exact), None
                )
            if scaled_mm:
                a, b = scaled_mm[key], scaled_mm[peer_key]
                comparisons[-1]["scaled_mm"] = dict(
                    stock_dispatch=[a["dispatch"], b["dispatch"]],
                    physical_activation_rows=[a["activation_shape"][0], b["activation_shape"][0]],
                    activation_scales=[a["activation_scale"], b["activation_scale"]],
                    weight_binding_equal=all(a[field] == b[field] for field in
                                             ("weight_binding", "weight_shape", "weight_stride", "weight_scale")),
                    quantized_input_equal=next(
                        exact for site, exact in equal.items() if site.endswith("/quantized_coefficient_input")
                    ),
                )
            if replays:
                a, b = replays[key], replays[peer_key]
                comparisons[-1]["fixed_m4_replay"] = dict(
                    solo_kernels_equal=a["outputs"]["wv"] == a["outputs"]["torch"],
                    peer_kernels_equal=b["outputs"]["wv"] == b["outputs"]["torch"],
                    solo_vs_peer_same_kernel={
                        name: a["outputs"][name] == b["outputs"][name] for name in ("wv", "torch")
                    },
                    live_anchor_equal=[
                        a["outputs"]["stock"] == a["outputs"]["wv"],
                        b["outputs"]["stock"] == b["outputs"]["torch"],
                    ],
                    solo_errors=a["max_abs_errors"], paired_errors=b["max_abs_errors"],
                )
    result = dict(receipts=len(records), comparisons=comparisons,
                  bundle_sha256=sha256(b"".join(path.read_bytes() for path in files)).hexdigest())
    if context:
        result["context_bundle_sha256"] = sha256(b"".join(
            path.read_bytes() for path in context_files)).hexdigest()
    if cache:
        result["cache_bundle_sha256"] = sha256(b"".join(
            path.read_bytes() for path in cache_files)).hexdigest()
        result["cache_writer_slots_match_reader"] = True
    if layer_frames:
        result["detailed_first_layer"] = detailed_layer_frames
        result["layer_bundle_sha256"] = sha256(b"".join(
            path.read_bytes() for path in layer_files)).hexdigest()
    if scaled_mm:
        result["scaled_mm_bundle_sha256"] = sha256(b"".join(
            path.read_bytes() for path in scaled_mm_files)).hexdigest()
    if substitutions:
        result["substitution_bundle_sha256"] = sha256(b"".join(
            path.read_bytes() for path in substitution_files)).hexdigest()
        result["substitution_controls_pass"] = True
    if replays:
        result["fixed_m4_bundle_sha256"] = sha256(b"".join(
            path.read_bytes() for path in replay_files)).hexdigest()
    return result


def assess_target_verifier(root, packets):
    files = sorted((root / "observer").glob("target-verifier-rank-*.json"))
    if not files:
        return None
    records = [{}, {}]
    required = {"hidden", "target_logits", "sampled_ids", "sampled_count", "rejected_count"}
    for path in files:
        row = json.loads(path.read_text())
        rank, step, slot = row["rank"], row["step"], row["slot"]
        packet = packets[rank][step]
        start, stop = packet["query_starts"][slot:slot + 2]
        if (rank not in (0, 1) or step in records[rank] or row["owner"] != packet["owners"][slot]
                or packet["positions"][start:stop] != [49, 50, 51, 52]
                or not required <= set(row["hashes"]) or len(row["target_top2_margin"]) != 4
                or not 0 <= row["sampled_count"] <= 4 or not 0 <= row["rejected_count"] <= 3):
            raise ValueError("Target verifier record does not bind to its focal packet")
        records[rank][step] = row
    if set(records[0]) != set(records[1]) or len(records[0]) != 4:
        raise ValueError("Expected four target verifier packets on both ranks")
    comparisons = []
    for rank, rank_rows in enumerate(records):
        for solo_step, solo in rank_rows.items():
            base = packets[rank][solo_step]
            if len(base["owners"]) != 1:
                continue
            for peer_step, peer in rank_rows.items():
                other = packets[rank][peer_step]
                if len(other["owners"]) != 2:
                    continue
                if (base["input_hmac"][0] != other["input_hmac"][peer["slot"]]
                        or set(solo["hashes"]) != set(peer["hashes"])):
                    raise ValueError("Target verifier operands do not share exact input IDs")
                comparisons.append(dict(
                    rank=rank, solo_step=solo_step, peer_step=peer_step, peer_slot=peer["slot"],
                    hidden_exact=solo["hashes"]["hidden"] == peer["hashes"]["hidden"],
                    raw_target_logits_exact=solo["hashes"]["target_logits"] == peer["hashes"]["target_logits"],
                    draft_logits_exact=(None if "draft_logits" not in solo["hashes"]
                                        else solo["hashes"]["draft_logits"] == peer["hashes"]["draft_logits"]),
                    sampled_counts=[solo["sampled_count"], peer["sampled_count"]],
                    rejected_counts=[solo["rejected_count"], peer["rejected_count"]],
                    sampled_ids_exact=solo["accepted_wire_hmac"] == peer["accepted_wire_hmac"],
                    target_top2_margins=[solo["target_top2_margin"], peer["target_top2_margin"]],
                ))
    if len(comparisons) != 8:
        raise ValueError("Missing solo and paired target verifier comparisons")
    gdn = assess_gdn(root, packets)
    if gdn is not None:
        matching_state = {
            (row["rank"], row["solo_step"], row["mixed_step"]): row
            for row in gdn["matches"] if row["positions"] == (49, 50, 51, 52)
        }
        if len(matching_state) != len(comparisons):
            raise ValueError("Target GDN entry states do not cover the matched verifier comparisons")
        for row in comparisons:
            entry = matching_state[row["rank"], row["solo_step"], row["peer_step"]]
            if entry["mixed_owner_slot"] != row["peer_slot"]:
                raise ValueError("Target GDN entry and verifier disagree on the focal slot")
            row["gdn_entry"] = {field: entry[field] for field in
                                ("accepted_tokens", "convolution_equal", "recurrent_equal")}
    return dict(records_by_rank=list(map(len, records)), comparisons=comparisons,
                bundle_sha256=sha256(b"".join(path.read_bytes() for path in files)).hexdigest())


def assess_target_layers(root, verifier, packets):
    files = sorted((root / "observer").glob("target-layer-rank-*.json"))
    sweep_marker = root / "observer" / "target-layer-sweep"
    sweep = sweep_marker.is_file()
    if tail_predecessor is not None and not sweep:
        raise ValueError("Tail sweep requires the decoder sweep observer")
    layer_two = (root / "observer" / "target-layer-two").is_file()
    substitution = (root / "observer" / "target-gdn-substitution").is_file()
    norm_installed = (root / "observer" / "target-gdn-norm-installed-apply").is_file()
    if not files:
        if sweep or layer_two:
            raise ValueError("Missing requested target decoder trace")
        return None
    sites = ("input", "after_ple", "attention_input", "attention_injection",
             "attention_result", "mlp_input", "mlp_injection", "mlp_residual", "mlp_result")
    if layer_two:
        sites = ("input", "prior_block", "prior_injection", "after_ple", "pre_mix_block",
                 "pre_mix_injection", "attention_residual", "attention_input",
                 "attention_injection", "attention_result", "mlp_input", "mlp_injection",
                 "mlp_residual", "mlp_result")
    if (root / "observer" / "target-gdn-two").is_file():
        attention_return = sites.index("attention_result")
        gdn_sites = ("gdn.qkv", "gdn.a", "gdn.b", "gdn.conv",
                     "gdn.recurrent", "gdn.z", "gdn.normalized")
        if (root / "observer" / "target-gdn-projection").is_file():
            gdn_sites += ("gdn.out_local",)
            if substitution:
                gdn_sites += ("gdn.out_replayed",)
            gdn_sites += ("gdn.out_reduced",)
        sites = sites[:attention_return] + gdn_sites + sites[attention_return:]
    post_norm_boundary = (root / "observer" / "target-post-norm-boundary").is_file()
    trace_20_23 = (root / "observer" / "target-layer-20-23-exits").is_file()
    trace_20_boundary = (root / "observer" / "target-layer-20-boundary").is_file()
    trace_21_boundary = (root / "observer" / "target-layer-21-boundary").is_file()
    trace_hc22 = (root / "observer" / "target-layer-22-hc").is_file()
    trace_23 = (root / "observer" / "target-layer-23-boundary").is_file()
    trace_qsa23 = (root / "observer" / "target-layer-23-qsa").is_file()
    trace_24 = (root / "observer" / "target-layer-24-boundary").is_file()
    post_24 = (root / "observer" / "target-post-layer-twenty-four-tail").is_file()
    trace_25 = (root / "observer" / "target-layer-25-boundary").is_file()
    trace_26 = (root / "observer" / "target-layer-26-boundary").is_file()
    mlp26 = (root / "observer" / "target-layer-26-mlp").is_file()
    if sweep:
        sweep_limit = int(sweep_marker.read_text().strip() or 40)
        if not 1 <= sweep_limit <= 40:
            raise ValueError("Invalid target layer sweep limit")
        tail_sample = (root / "observer" / "target-layer-sweep-sample-tail").is_file()
        tail_layers = {8, 9, 11, 19, 27, 39}
        if (root / "observer" / "target-hc-projection-family-tail").is_file():
            tail_layers = {8, 9, 10, 11}
        if (root / "observer" / "target-gdn-thirteen").is_file():
            tail_layers |= {12, 13}
        if norm_installed:
            tail_layers |= {14, 15, 16}
        if any((root / "observer" / marker).is_file() for marker in (
            "target-post-norm-family-tail", "target-post-norm-exit-tail",
        )):
            sweep_limit = 4
            tail_layers = {13, 16, 17, 19, 23}
        if post_norm_boundary:
            sweep_limit = 4
            tail_layers = {13, 16, 17, 18, 19}
        if (root / "observer" / "target-post-layer-eighteen-tail").is_file():
            tail_layers = {13, 19, 24, 31, 39}
        if trace_20_23:
            tail_layers = {13, 20, 21, 22, 23}
        if trace_20_boundary:
            tail_layers = {13, 19, 20}
        if (root / "observer" / "target-post-layer-twenty-tail").is_file():
            tail_layers = {13, 21, 24}
        if trace_21_boundary:
            tail_layers = {13, 21}
        if (root / "observer" / "target-post-layer-twenty-one-tail").is_file():
            tail_layers = {13, 22, 24}
        if trace_hc22:
            tail_layers = {13, 22}
        if trace_23:
            tail_layers = {13, 23, 24}
        if trace_qsa23:
            tail_layers = {13, 23}
        if trace_24:
            tail_layers = {13, 24}
        if post_24:
            tail_layers = {13, 25, 28}
        if trace_25:
            tail_layers = {13, 25}
        if trace_26:
            tail_layers = {13, 26, 28}
        if mlp26:
            tail_layers = {13, 26}
        exit_layers = [
            layer for layer in range(40) if layer < sweep_limit or (tail_sample and layer in tail_layers)
        ]
        if tail_predecessor is not None:
            exit_layers = list(range(26, 29 if trace_layer_28 else 32))
        if late_resident_exits:
            exit_layers = [28, 29] if trace_layer29 and not trace_exit30_after_gdn29 else [28, 29, 30]
        if trace_layer29:
            sites += tuple(f"layer29.{name}" for name in (
                "attention_input", "attention_result", "mlp_input",
            ))
        if trace_layer30:
            sites += tuple(f"layer30.{name}" for name in (
                "attention_input", "attention_result", "mlp_input",
            ))
        if trace_layer_28:
            sites += tuple(f"layer28.{name}" for name in (
                "attention_input", "attention_result", "mlp_input", "mlp_result",
            ))
        sites += tuple(
            f"exit.{layer:02d}.{name}"
            for layer in exit_layers for name in ("residual", "block", "injection")
        )
    qsa_three = (root / "observer" / "target-qsa-three").is_file()
    qsa_substitution = (root / "observer" / "target-qsa-substitution").is_file()
    qsa_out = (root / "observer" / "target-qsa-out-substitution").is_file()
    if qsa_three:
        sites += ("layer3.input", "layer3.attention_input", "qsa.input", "qsa.raw-qkv",
                  "qsa.effective-qkv", "qsa.selected", "qsa.main-query",
                  "qsa.attention-result", "qsa.projection-input", "qsa.projection-output",
                  "layer3.attention_result", "layer3.mlp_input", "layer3.mlp_result")
    if qsa_out:
        projection_output = sites.index("qsa.projection-output")
        sites = sites[:projection_output] + (
            "qsa.out_local", "qsa.out_replayed", "qsa.out_reduced",
        ) + sites[projection_output:]
    layer_four_replay = (root / "observer" / "target-gdn-four-replay").is_file()
    if (root / "observer" / "target-gdn-four").is_file():
        sites += ("layer4.input", "layer4.attention_input", "gdn4.qkv", "gdn4.a", "gdn4.b",
                  "gdn4.conv", "gdn4.recurrent", "gdn4.z", "gdn4.normalized", "gdn4.out_local",
                  "gdn4.out_reduced", "layer4.attention_result", "layer4.mlp_input", "layer4.mlp_result")
    hc_four = (root / "observer" / "target-hc-four").is_file()
    hc_four_down = (root / "observer" / "target-hc-four-down").is_file()
    if layer_four_replay:
        index = sites.index("gdn4.qkv")
        sites = sites[:index] + ("gdn4.qkvz_raw", "gdn4.qkvz_replayed") + sites[index:]
        index = sites.index("gdn4.out_reduced")
        sites = sites[:index] + ("gdn4.out_replayed",) + sites[index:]
    if hc_four:
        index = sites.index("layer4.mlp_input")
        hc_sites = ("hc4.residual_in", "hc4.block_in", "hc4.injection_in",
                    "hc4.residual_out", "hc4.norm", "hc4.down", "hc4.injection_out",
                    "hc4.silu", "hc4.up_stock", "hc4.up_replayed", "hc4.mixed")
        if hc_four_down:
            activation = hc_sites.index("hc4.silu")
            hc_sites = hc_sites[:activation] + ("hc4.down_replayed",) + hc_sites[activation:]
        sites = sites[:index] + hc_sites + sites[index:]
    norm_replay = (root / "observer" / "target-gdn-norm-replay").is_file()
    norm_shadow = (root / "observer" / "target-gdn-norm-native-shadow").is_file()
    norm_apply = (root / "observer" / "target-gdn-norm-native-apply").is_file()
    norm_fused = (root / "observer" / "target-gdn-norm-fused-apply").is_file()
    norm_fp64 = (root / "observer" / "target-gdn-norm-fp64-apply").is_file()
    if (root / "observer" / "target-gdn-thirteen").is_file():
        sites += ("layer13.input", "layer13.attention_input", "gdn13.qkv", "gdn13.a",
                  "gdn13.b", "gdn13.conv", "gdn13.recurrent", "gdn13.z", "gdn13.normalized",
                  "layer13.attention_result", "layer13.mlp_input", "layer13.mlp_result")
    if norm_replay:
        index = sites.index("layer13.attention_result")
        sites = sites[:index] + ("gdn13.normalized_replayed",) + sites[index:]
    if post_norm_boundary:
        sites += tuple(
            f"layer{layer}.{boundary}"
            for layer in (18, 19) for boundary in ("attention_result", "mlp_input")
        )
    if ((root / "observer" / "target-layer-eighteen-gdn").is_file()
            and not (root / "observer" / "target-omit-carried-gdn18-trace").is_file()):
        sites += (
            "layer18.attention_input", "gdn18.qkv", "gdn18.a", "gdn18.b",
            "gdn18.conv", "gdn18.recurrent", "gdn18.z", "gdn18.normalized",
        )
    mlp21 = (root / "observer" / "target-layer-21-mlp").is_file()
    mlp_layer = 26 if mlp26 else 21 if mlp21 else 18
    trace_mlp = mlp26 or not (root / "observer" / "target-post-layer-twenty-one-tail").is_file()
    if trace_mlp and (mlp21 or (root / "observer" / "target-layer-eighteen-mlp").is_file()):
        sites += tuple(f"mlp{mlp_layer}.{site}" for site in (
            "experts_input", "router_logits", "shared_output", "experts_output",
        ))
    if trace_mlp and (mlp21 or (root / "observer" / "target-layer-eighteen-mlp-split").is_file()):
        sites += tuple(f"mlp{mlp_layer}.{site}" for site in (
            "shared_gate_up", "shared_down_input", "shared_down", "shared_gate", "routed_before_combine",
        ))
    if trace_20_boundary and not trace_26:
        sites += (
            "layer20.attention_residual", "layer20.attention_input", "layer20.attention_injection",
            "layer20.attention_result", "layer20.mlp_input",
        )
    gdn_layer = 22 if (root / "observer" / "target-layer-22-boundary").is_file() else 21
    if trace_21_boundary:
        boundary_layer = 26 if trace_26 else 25 if trace_25 else 24 if trace_24 else 23 if trace_23 else gdn_layer
        sites += tuple(f"layer{boundary_layer}.{site}" for site in ("attention_input", "attention_result", "mlp_input"))
    trace_gdn = trace_26 or trace_25 or trace_24 or (
        not (trace_hc22 or trace_23)
        and (trace_21_boundary or (root / "observer" / "target-layer-20-gdn").is_file())
    )
    if trace_gdn and (trace_26 or trace_25 or not post_24):
        if trace_26:
            gdn_layer = 26
        elif trace_25:
            gdn_layer = 25
        elif trace_24:
            gdn_layer = 24
        elif not trace_21_boundary:
            gdn_layer = 20
        stages = ("out_local", "out_reduced")
        if not mlp26:
            stages = ("qkv", "a", "b", "conv", "recurrent", "z", "normalized") + stages
        sites += tuple(f"gdn{gdn_layer}.{stage}" for stage in stages)
    if trace_gdn_28:
        sites += tuple(f"gdn28.{stage}" for stage in (
            "qkv", "a", "b", "conv", "recurrent", "z", "normalized", "out_local", "out_reduced",
        ))
    gdn29_sites = tuple(f"gdn29.{stage}" for stage in (
        "qkv", "z", "a", "b", "conv", "recurrent", "normalized", "out_local", "out_reduced",
    )) if trace_gdn29 else ()
    sites += gdn29_sites
    if gdn30_projection_only:
        sites += ("gdn30.qkv",)
        if (root / "observer" / "target-gdn30-operands").is_file():
            sites += ("gdn30.z",)
    elif trace_gdn30:
        sites += tuple(f"gdn30.{stage}" for stage in (
            "qkv", "z", "a", "b", "conv", "recurrent", "normalized", "out_local", "out_reduced",
        ))
    if trace_hc22:
        sites += tuple(f"hc22.{name}" for name in (
            "residual_in", "block_in", "injection_in", "residual_out", "norm", "down", "up",
        ))
    if trace_qsa23 and not trace_24:
        sites += tuple(f"qsa23.{stage}" for stage in (
            "raw-qkv", "selected", "main-query", "attention-result",
            "projection-input", "out_local", "out_reduced",
        ))
    records = {}
    for path in files:
        row = json.loads(path.read_text())
        key = row["rank"], row["step"]
        peer_sites = {"gdn.out_peer_stock", "gdn.out_peer_replayed"}
        packet = packets[row["rank"]][row["step"]]
        expected_sites = set(sites)
        explicit_qkv = {"qsa.query", "qsa.key", "qsa.value", "qsa.gate"}
        if qsa_three and explicit_qkv & set(row["sites"]):
            expected_sites |= explicit_qkv
        if substitution and row["rank"] == 1 and len(packet["owners"]) == 2:
            expected_sites |= peer_sites
            if row["sites"].get("gdn.out_peer_stock") != row["sites"].get("gdn.out_peer_replayed"):
                raise ValueError("GDN substitution modified a peer row")
        if qsa_substitution and row["rank"] == 0 and len(packet["owners"]) == 2:
            expected_sites |= {"qsa.qkv_peer_stock", "qsa.qkv_peer_replayed"}
            if row["sites"].get("qsa.qkv_peer_stock") != row["sites"].get("qsa.qkv_peer_replayed"):
                raise ValueError("QSA substitution modified a peer row")
        if qsa_out and len(packet["owners"]) == 2:
            expected_sites |= {"qsa.out_peer_stock", "qsa.out_peer_replayed"}
            if row["sites"].get("qsa.out_peer_stock") != row["sites"].get("qsa.out_peer_replayed"):
                raise ValueError("QSA output substitution modified a peer row")
        if layer_four_replay and len(packet["owners"]) == 2:
            for site in ("gdn4.qkvz", "gdn4.out"):
                stock, replayed = site + "_peer_stock", site + "_peer_replayed"
                expected_sites |= {stock, replayed}
                if row["sites"].get(stock) != row["sites"].get(replayed):
                    raise ValueError(f"Layer-four replay modified a peer row at {site}")
        if hc_four and len(packet["owners"]) == 2:
            expected_sites |= {"hc4.up_peer_stock", "hc4.up_peer_replayed"}
            if row["sites"].get("hc4.up_peer_stock") != row["sites"].get("hc4.up_peer_replayed"):
                raise ValueError("Layer-four HyperConnection replay modified a peer row")
        if hc_four_down and len(packet["owners"]) == 2:
            expected_sites |= {"hc4.down_peer_stock", "hc4.down_peer_replayed"}
            if row["sites"].get("hc4.down_peer_stock") != row["sites"].get("hc4.down_peer_replayed"):
                raise ValueError("Layer-four HyperConnection down replay modified a peer row")
        if norm_replay and row["rank"] == 1 and len(packet["owners"]) == 2:
            expected_sites |= {"gdn13.norm_peer_stock", "gdn13.norm_peer_replayed"}
            if row["sites"].get("gdn13.norm_peer_stock") != row["sites"].get("gdn13.norm_peer_replayed"):
                raise ValueError("GDN normalization replay modified a peer row")
        if key in records or set(row["sites"]) != expected_sites:
            raise ValueError(f"Invalid target layer frame {key}: missing={sorted(expected_sites - row['sites'].keys())}, extra={sorted(row['sites'].keys() - expected_sites)}")
        if (row["owner"] != packet["owners"][row["slot"]]
                or any(len(row["sites"][name]) != 4 for name in sites)):
            raise ValueError("Target layer frame does not bind to its four verifier rows")
        records[key] = row
    if qsa_three:
        paths_used = {frozenset(row["sites"]) & explicit_qkv for row in records.values()}
        if len(paths_used) != 1:
            raise ValueError("QSA prepare route changed across the matched packets")
        if paths_used.pop():
            insertion = sites.index("qsa.selected")
            sites = sites[:insertion] + ("qsa.query", "qsa.key", "qsa.value", "qsa.gate") + sites[insertion:]
    comparisons = []
    used = set()
    for case in verifier["comparisons"]:
        solo_key = case["rank"], case["solo_step"]
        peer_key = case["rank"], case["peer_step"]
        used.update((solo_key, peer_key))
        solo, peer = records[solo_key], records[peer_key]
        if solo["slot"] != 0 or peer["slot"] != case["peer_slot"]:
            raise ValueError("Target layer frame has an unexpected focal slot")
        row_exact = {
            site: [a == b for a, b in zip(solo["sites"][site], peer["sites"][site], strict=True)]
            for site in sites
        }
        comparisons.append(dict(
            rank=case["rank"], solo_step=case["solo_step"], peer_step=case["peer_step"],
            first_differing_site=next((site for site in sites if not all(row_exact[site])), None),
            **({"gdn29_first_differing_stage": next(
                (site for site in gdn29_sites if not all(row_exact[site])), None
            )} if trace_gdn29 else {}),
            **(
                {
                    "first_differing_exit": next(
                        (site for site in sites if site.startswith("exit.") and not all(row_exact[site])),
                        None,
                    ),
                    "differing_row_indices": {
                        site: "".join(str(index) for index, exact in enumerate(matches) if not exact)
                        for site, matches in row_exact.items() if not all(matches)
                    },
                }
                if sweep else {"row_exact": row_exact}
            ),
        ))
    if used != set(records):
        raise ValueError("Unmatched target layer frames")
    relocations = {}
    step_remaps = {}

    def verify_baseline_packet(baseline, prior, row):
        packet_name = "packet-rank-{rank}-step-{step:03}.json".format(**prior)
        stock_packet = json.loads((baseline / "observer" / packet_name).read_text())
        live_packet = packets[row["rank"]][row["step"]]
        # Request IDs and physical cache allocations are local to each run.
        # Compare logical packets here and verify exact arithmetic operands
        # at the relevant projection boundary before crediting a replay.
        runtime_fields = {"rank", "owners", "cache_slots", "step"}
        if (prior["rank"] != row["rank"] or prior["slot"] != row["slot"]
                or prior["owner"] != stock_packet["owners"][prior["slot"]]
                or len(stock_packet["owners"]) != len(live_packet["owners"])
                or {k: v for k, v in stock_packet.items() if k not in runtime_fields}
                != {k: v for k, v in live_packet.items() if k not in runtime_fields}):
            raise ValueError("Projection substitution and baseline focal packets differ")
        if stock_packet["cache_slots"] != live_packet["cache_slots"]:
            relocations.setdefault(baseline.name, []).append([row["rank"], row["step"]])
        if prior["step"] != row["step"]:
            step_remaps.setdefault(baseline.name, []).append([row["rank"], prior["step"], row["step"]])

    def baseline_pairs(baseline, paths):
        # Insertion order is rank then verifier order, from sorted filenames.
        for path, row in zip(paths, records.values(), strict=True):
            prior = json.loads(path.read_text())
            verify_baseline_packet(baseline, prior, row)
            yield prior, row

    result = dict(sites_compared=len(sites), comparisons=comparisons,
                  bundle_sha256=sha256(b"".join(path.read_bytes() for path in files)).hexdigest())
    replay_marker = (root / "observer" / "target-gdn28-qkvz-replay").is_file()
    if late_resident_exits and not (replay_marker and tail_predecessor is not None
            and (tail_predecessor / "observer" / "target-gdn28-qkvz-replay").is_file()):
        raise ValueError("Late exits require unchanged layer 28 replay in both panels")
    replay_28 = replay_marker and not late_resident_exits
    if replay_28 and not (trace_gdn_28 and tail_predecessor is not None):
        raise ValueError("Layer 28 causal replay requires the passive GDN predecessor")
    if tail_predecessor is not None:
        wire_names = ("off-before.json", "off-after.json") if replay_28 else (
            "off-before.json", "on.json", "off-after.json",
        )
        rejected_on = None
        for name in wire_names:
            original, actual = [(path / name).read_bytes() for path in (tail_predecessor, root)]
            if original == actual:
                continue
            if (not replay_gdn29 or name != "on.json"
                    or sha256(original).hexdigest() != "97583b8b186aae4bd0c67ac66d5d4fc748ae5dc631ba004e3c0f615885f88250"
                    or sha256(actual).hexdigest() != "46e5914deb442b2da90ce9106cd4a3f91ca2a43517ae33da28f05afd7dedd8c4"
                    or (root / "rejected-on-retained.sha256").read_text().strip() != sha256(actual).hexdigest()):
                raise ValueError(f"Tail sweep changed the predecessor wire at {name}")
            rejected_on = sha256(actual).hexdigest()
        prior_paths = sorted((tail_predecessor / "observer").glob("target-layer-rank-*.json"))
        sampled_buffer_changes = 0
        downstream_verifier_changes = []
        for prior, row in baseline_pairs(tail_predecessor, prior_paths):
            prior_sites = prior["sites"]
            live_sites = row["sites"]
            expected = {name for name in prior_sites if not name.startswith("exit.")}
            if replay_28:
                expected = {name for name in expected
                            if not name.startswith(("gdn28.", "layer28."))
                            or name == "layer28.attention_input"}
            preserved_exits = (26, 27) if replay_28 else (26, 27, 28) if trace_layer_28 else (26,)
            if late_resident_exits:
                preserved_exits = (28, 29) if trace_layer29 else (28,)
            if replay_gdn29:
                expected = {name for name in expected
                            if not name.startswith(("gdn29.", "layer29."))
                            or name in {"layer29.attention_input", "gdn29.a", "gdn29.b"}}
                preserved_exits = (28,)
            expected |= {f"exit.{layer:02d}.{name}" for layer in preserved_exits
                         for name in ("residual", "block", "injection")}
            if any(prior_sites[name] != live_sites.get(name) for name in expected):
                raise ValueError("Tail sweep changed a predecessor boundary fingerprint")
            if replay_28:
                continue
            verifier_name = "target-verifier-rank-{rank}-step-{step:03}.json"
            prior_verifier = json.loads(
                (tail_predecessor / "observer" / verifier_name.format(**prior)).read_text()
            )
            live_verifier = json.loads(
                (root / "observer" / verifier_name.format(**row)).read_text()
            )
            prior_hashes = prior_verifier["hashes"]
            live_hashes = live_verifier["hashes"]
            if (prior_hashes.keys() != live_hashes.keys()
                    or prior_verifier["accepted_wire_hmac"] != live_verifier["accepted_wire_hmac"]):
                raise ValueError("Tail sweep changed verifier schema or accepted IDs")
            differences = sorted(name for name in prior_hashes
                                 if name != "sampled_ids" and prior_hashes[name] != live_hashes[name])
            if differences:
                if not replay_gdn29:
                    raise ValueError("Tail sweep changed predecessor verifier arithmetic")
                downstream_verifier_changes.append(
                    dict(rank=row["rank"], step=row["step"], changed_fields=differences)
                )
            sampled_buffer_changes += prior_hashes["sampled_ids"] != live_hashes["sampled_ids"]
        result["tail_predecessor_run"] = tail_predecessor.name
        if replay_28:
            result["tail_predecessor_off_wire_and_upstream_boundaries_exact"] = True
        else:
            result["tail_predecessor_wire_and_common_boundaries_exact"] = rejected_on is None
            result["cross_run_sampled_buffer_digest_changes"] = sampled_buffer_changes
        if rejected_on:
            result["qualification_rejected_on_wire_sha256"] = rejected_on
            result["diagnostic_off_wires_and_upstream_boundaries_exact"] = True
        if replay_gdn29:
            result["gdn29_replay_upstream_boundaries_exact"] = True
            result["gdn29_replay_changed_verifier_fields"] = downstream_verifier_changes
        result["early_exits_recaptured"] = False
    if substitution:
        if len(sys.argv) != (3 + qsa_substitution + qsa_out + layer_four_replay
                             + hc_four + hc_four_down + norm_replay + norm_shadow):
            raise ValueError("Projection substitution requires the preserved stock run directories")
        baseline = Path(sys.argv[2])
        if not ((baseline / "off-before.json").read_bytes()
                == (root / "off-before.json").read_bytes()
                == (root / "off-after.json").read_bytes()):
            raise ValueError("GDN substitution off controls differ from the stock bracket")
        stock_paths = sorted((baseline / "observer").glob("target-layer-rank-*.json"))
        pairs = list(baseline_pairs(baseline, stock_paths))
        for prior, row in pairs:
            if any(prior["sites"][site] != row["sites"][site]
                   for site in ("gdn.normalized", "gdn.out_local")):
                raise ValueError("GDN substitution did not reproduce the archived stock projection")
        result["stock_baseline_bundle_sha256"] = sha256(
            b"".join(path.read_bytes() for path in stock_paths)).hexdigest()
        result["stock_baseline_run"] = baseline.name
        result["stock_focal_operands_and_outputs_exact"] = True
        result["peer_local_rows_unchanged"] = True
        changes = []
        for prior, row in pairs:
            filename = "target-verifier-rank-{rank}-step-{step:03}.json"
            observed = json.loads((root / "observer" / filename.format(**row)).read_text())
            stock = json.loads((baseline / "observer" / filename.format(**prior)).read_text())
            changes.append(dict(
                rank=observed["rank"], step=observed["step"],
                target_logits_exact=observed["hashes"]["target_logits"] == stock["hashes"]["target_logits"],
                sampled_ids_exact=observed["accepted_wire_hmac"] == stock["accepted_wire_hmac"],
            ))
        result["verifier_vs_stock"] = changes
    if qsa_substitution:
        baseline = Path(sys.argv[3])
        paths = sorted((baseline / "observer").glob("target-layer-rank-*.json"))
        for prior, row in baseline_pairs(baseline, paths):
            for site in ("qsa.input", "qsa.raw-qkv", "gdn.out_replayed", "gdn.out_reduced"):
                if row["sites"][site] != prior["sites"][site]:
                    raise ValueError(f"QSA substitution changed its baseline at {site}")
        result["qsa_baseline_bundle_sha256"] = sha256(
            b"".join(path.read_bytes() for path in paths)).hexdigest()
        result["qsa_baseline_run"] = baseline.name
        result["qsa_baseline_focal_operands_and_stock_outputs_exact"] = True
        result["qsa_peer_local_rows_unchanged"] = True
    if qsa_out:
        baseline = Path(sys.argv[4])
        paths = sorted((baseline / "observer").glob("target-layer-rank-*.json"))
        for prior, row in baseline_pairs(baseline, paths):
            for site in ("qsa.effective-qkv", "qsa.selected", "qsa.projection-input"):
                if row["sites"][site] != prior["sites"][site]:
                    raise ValueError(f"QSA output substitution changed its baseline at {site}")
        result["qsa_output_baseline_run"] = baseline.name
        result["qsa_output_baseline_bundle_sha256"] = sha256(
            b"".join(path.read_bytes() for path in paths)).hexdigest()
        result["qsa_output_baseline_exact"] = True
        result["qsa_output_peer_local_rows_unchanged"] = True
    if layer_four_replay:
        baseline = Path(sys.argv[5])
        paths = sorted((baseline / "observer").glob("target-layer-rank-*.json"))
        for prior, row in baseline_pairs(baseline, paths):
            upstream_sites = ("layer4.input", "layer4.attention_input")
            if tail_predecessor is None:
                upstream_sites += ("exit.03.residual", "exit.03.block", "exit.03.injection")
            for site in upstream_sites:
                if row["sites"][site] != prior["sites"][site]:
                    raise ValueError(f"Layer-four replay changed its upstream baseline at {site}")
        result["gdn_four_baseline_run"] = baseline.name
        result["gdn_four_baseline_bundle_sha256"] = sha256(
            b"".join(path.read_bytes() for path in paths)).hexdigest()
        result["gdn_four_peer_rows_unchanged"] = True
    if hc_four:
        baseline = Path(sys.argv[6])
        paths = sorted((baseline / "observer").glob("target-layer-rank-*.json"))
        for prior, row in baseline_pairs(baseline, paths):
            for site in ("layer4.input", "layer4.attention_input", "layer4.attention_result",
                         "gdn4.qkvz_replayed", "gdn4.out_replayed", "gdn4.out_reduced"):
                if row["sites"][site] != prior["sites"][site]:
                    raise ValueError(f"Layer-four HyperConnection trace changed its baseline at {site}")
        result["hc_four_baseline_run"] = baseline.name
        result["hc_four_baseline_bundle_sha256"] = sha256(
            b"".join(path.read_bytes() for path in paths)).hexdigest()
        result["hc_four_peer_rows_unchanged"] = True
    if hc_four_down:
        baseline = Path(sys.argv[7])
        paths = sorted((baseline / "observer").glob("target-layer-rank-*.json"))
        for prior, row in baseline_pairs(baseline, paths):
            for site in ("hc4.residual_out", "hc4.norm", "hc4.down", "hc4.injection_out"):
                if row["sites"][site] != prior["sites"][site]:
                    raise ValueError(f"HyperConnection down replay changed its stock baseline at {site}")
        result["hc_four_down_baseline_run"] = baseline.name
        result["hc_four_down_baseline_bundle_sha256"] = sha256(
            b"".join(path.read_bytes() for path in paths)).hexdigest()
        result["hc_four_down_peer_rows_unchanged"] = True
    if norm_replay:
        baseline = Path(sys.argv[8])
        paths = sorted((baseline / "observer").glob("target-layer-rank-*.json"))
        for prior, row in baseline_pairs(baseline, paths):
            for site in ("layer13.input", "gdn13.recurrent", "gdn13.z", "gdn13.normalized"):
                if row["sites"][site] != prior["sites"][site]:
                    raise ValueError(f"GDN normalization replay changed its baseline at {site}")
        norm_paths = sorted((root / "observer").glob("gdn-norm-rank-*.json"))
        norm_rows = [json.loads(path.read_text()) for path in norm_paths]
        expected = {key for key in records if key[0] == 1}
        if len(norm_rows) != len(expected) or {(row["rank"], row["step"]) for row in norm_rows} != expected:
            raise ValueError("Incomplete GDN normalization reference panel")
        for row in norm_rows:
            frame = records[row["rank"], row["step"]]
            if (row["owner"], row["slot"]) != (frame["owner"], frame["slot"]):
                raise ValueError("GDN normalization reference has different focal ownership")
            del row["owner"]
        if len({row["weight_sha256"] for row in norm_rows}) != 1:
            raise ValueError("GDN normalization modified the reference weight")
        result["gdn_norm_baseline_run"] = baseline.name
        result["gdn_norm_fp64_reference"] = norm_rows
        result["gdn_norm_peer_rows_unchanged"] = True
        if norm_shadow:
            shadow_baseline = Path(sys.argv[9])
            shadow_wires = ("off-before.json", "on.json", "off-after.json")
            shadow_matches = {
                filename: json.loads((shadow_baseline / filename).read_text()) == wire
                for filename, wire in zip(shadow_wires, wires, strict=True)
            }
            gdn18_apply = (root / "observer" / "target-gdn18-qkvz-replay").is_file()
            if not all(match for name, match in shadow_matches.items()
                       if not gdn18_apply or name != "on.json"):
                raise ValueError("Native shadow changed the verified replay's wire or counters")
            baseline_norm = sorted((shadow_baseline / "observer").glob("gdn-norm-rank-*.json"))
            reference_weights = {json.loads(path.read_text())["weight_sha256"] for path in baseline_norm}
            if reference_weights != {row["weight_sha256"] for row in norm_rows}:
                raise ValueError("GDN native shadow did not retain the qualified checkpoint weight")
            result["gdn_native_shadow_wire_exact"] = all(shadow_matches.values())
            result["gdn_native_shadow_baseline_run"] = shadow_baseline.name
            records_by_step = {row["step"]: row for row in norm_rows}
            shadow_comparisons = []
            for comparison in comparisons:
                if comparison["rank"] != 1:
                    continue
                solo = records_by_step[comparison["solo_step"]]
                mixed = records_by_step[comparison["peer_step"]]
                if any(len(row["shadow_row_sha256"]) != 4 for row in (solo, mixed)):
                    raise ValueError("Incomplete GDN normalization shadow rows")
                shadow_comparisons.append(dict(
                    solo_step=comparison["solo_step"], mixed_step=comparison["peer_step"],
                    rows_exact=[a == b for a, b in zip(
                        solo["shadow_row_sha256"], mixed["shadow_row_sha256"], strict=True)],
                ))
            if len(shadow_comparisons) != 4:
                raise ValueError("Incomplete matched GDN native shadow comparisons")
            result["gdn_native_shadow_comparisons"] = shadow_comparisons
            if norm_apply:
                for row in norm_rows:
                    frame = records[row["rank"], row["step"]]
                    if (frame["sites"]["gdn13.normalized_replayed"] != row["shadow_row_sha256"]
                            or any(row["shadow_vs_fp64_rounded_differences"])):
                        raise ValueError("GDN native apply did not reproduce the qualified shadow")
                baseline_paths = sorted((shadow_baseline / "observer").glob("target-layer-rank-*.json"))
                for prior, row in baseline_pairs(shadow_baseline, baseline_paths):
                    norm_sites = ("gdn13.normalized_replayed", "layer13.attention_result")
                    if tail_predecessor is None:
                        norm_sites += ("exit.13.residual", "exit.13.block", "exit.13.injection")
                    for site in norm_sites:
                        if row["sites"][site] != prior["sites"][site]:
                            raise ValueError(f"GDN native apply differs from the verified replay at {site}")
                result["gdn_native_apply_exact"] = True
                if norm_fused:
                    if norm_installed:
                        backend = "installed_fp64"
                    else:
                        backend = "fused_fp64" if norm_fp64 else "fused_precise_sigmoid"
                    if any(row["shadow_backend"] != backend for row in norm_rows):
                        raise ValueError("Declared fused normalization candidate was not executed")
                    result["gdn_fused_apply_exact"] = True
                    result["gdn_fused_apply_backend"] = backend
    if sweep:
        result["exit_layers_compared"] = len(exit_layers)
        result["exit_layer_indices"] = exit_layers
    if substitution:
        result["relocated_physical_cache_packets"] = relocations
        result["remapped_observer_steps"] = step_remaps
    return result


def assess_projection_family(root, packets, verifier):
    if not (root / "observer" / "target-projection-family").is_file():
        return None

    expected = {
        f"{layer}.{boundary}_hyper_connection.input_mix_weight_up.{operation}"
        for layer in range(5, 9) for boundary in ("attn", "mlp") for operation in ("down", "up")
    }
    expected |= {
        f"{layer}.linear_attn.qkvz" for layer in (5, 6, 8)
    }
    expected |= {f"{layer}.linear_attn.out_proj.out" for layer in (5, 6, 8)}
    expected |= {"7.self_attn.attn.qkv", "7.self_attn.o_proj.out"}
    if (root / "observer" / "target-projection-family-tail").is_file():
        if (root / "observer" / "target-post-norm-family-tail").is_file():
            tail_limit = 24
        else:
            tail_limit = 16 if (root / "observer" / "target-gdn-thirteen").is_file() else 39
        for layer in range(9, tail_limit + 1):
            if layer % 4 == 3:
                expected |= {f"{layer}.self_attn.attn.qkv", f"{layer}.self_attn.o_proj.out"}
            else:
                expected |= {f"{layer}.linear_attn.qkvz", f"{layer}.linear_attn.out_proj.out"}
    if (root / "observer" / "target-hc-projection-family-tail").is_file():
        expected |= {
            f"{layer}.{boundary}_hyper_connection.input_mix_weight_up.{operation}"
            for layer in range(9, 12) for boundary in ("attn", "mlp") for operation in ("down", "up")
        }
    if (root / "observer" / "target-gdn18-qkvz-replay").is_file():
        expected.add("18.linear_attn.qkvz")
    if (root / "observer" / "target-layer18-shared-gate-up-replay").is_file():
        expected.add("18.mlp.shared_expert.gate_up")
    if (root / "observer" / "target-gdn20-out-replay").is_file():
        expected.add("20.linear_attn.out_proj.out")
    if (root / "observer" / "target-gdn21-qkvz-replay").is_file():
        expected.add("21.linear_attn.qkvz")
    if (root / "observer" / "target-gdn21-out-replay").is_file():
        expected.add("21.linear_attn.out_proj.out")
    if (root / "observer" / "target-layer21-shared-gate-up-replay").is_file():
        expected.add("21.mlp.shared_expert.gate_up")
    if (root / "observer" / "target-hc22-down-replay").is_file():
        expected.add("22.attn_hyper_connection.input_mix_weight_up.down")
    if (root / "observer" / "target-gdn22-qkvz-replay").is_file():
        expected.add("22.linear_attn.qkvz")
    if (root / "observer" / "target-qsa23-qkv-replay").is_file():
        expected.add("23.self_attn.attn.qkv")
    if (root / "observer" / "target-qsa23-out-replay").is_file():
        expected.add("23.self_attn.o_proj.out")
    if (root / "observer" / "target-gdn25-qkvz-replay").is_file():
        expected.add("25.linear_attn.qkvz")
    if (root / "observer" / "target-gdn26-qkvz-replay").is_file():
        expected.add("26.linear_attn.qkvz")
    if (root / "observer" / "target-gdn28-qkvz-replay").is_file():
        expected.add("28.linear_attn.qkvz")
    if replay_gdn29:
        expected.add("29.linear_attn.qkvz")
    if replay_gdn30:
        expected.add("30.linear_attn.qkvz")
    if (root / "observer" / "target-gdn26-out-replay").is_file():
        expected.add("26.linear_attn.out_proj.out")
    if (root / "observer" / "target-layer26-shared-gate-up-replay").is_file():
        expected.add("26.mlp.shared_expert.gate_up")
    grouped = {}
    paths = sorted((root / "observer").glob("family-rank-*.json"))
    for path in paths:
        row = json.loads(path.read_text())
        rank, step, slot = row["rank"], row["step"], row["slot"]
        packet = packets[rank][step]
        if (len(packet["owners"]) != 2 or packet["owners"][slot] != row["owner"]
                or packet["computed_tokens_host"][slot] != 49):
            raise ValueError("Projection-family capture is outside the focal packet")
        panel = grouped.setdefault((rank, step), {})
        if row["site"] in panel:
            raise ValueError("Duplicate projection-family site")
        exact = row.pop("input_exact")
        stock = row.pop("stock_exact")
        replay = row.pop("replay_exact")
        peer = row.pop("peer_exact")
        if (any(len(v) != 4 for v in (exact, stock, replay, peer)) or not all(peer)
                or replay != ([True] * 4 if all(exact) else stock)):
            raise ValueError("Projection-family replacement violated its guard")
        panel[row["site"]] = dict(
            descriptor=row["descriptor"], input_exact=all(exact),
            stock_differing_rows=[i for i, equal in enumerate(stock) if not equal],
            replay_differing_rows=[i for i, equal in enumerate(replay) if not equal],
        )
    required = {(row["rank"], row["peer_step"]) for row in verifier["comparisons"]}
    if set(grouped) != required or any(set(panel) != expected for panel in grouped.values()):
        raise ValueError("Incomplete matched projection-family coverage")
    return dict(
        panels=[dict(rank=rank, step=step, sites=sites) for (rank, step), sites in grouped.items()],
        bundle_sha256=sha256(b"".join(path.read_bytes() for path in paths)).hexdigest(),
    )


target_verifier = assess_target_verifier(root, ranks)


print(json.dumps(dict(run=root.name, image=(root/'target/image-id.txt').read_text().strip(),
                      wire_sha256={p.stem: sha256(p.read_bytes()).hexdigest() for p in paths},
                      wire_bracket_exact=wires[0] == wires[1] == wires[2],
                      off_controls_exact=wires[0] == wires[2],
                      field_matches=field_matches,
                      counters={p.stem:{k:v['counters'] for k,v in w['cases'].items()}
                                for p,w in zip(paths,wires,strict=True)},
                      rank_records=list(map(len,ranks)), rank_semantics_match=rank_match,
                      rank_slot_vectors_match=same_slots, cache_group_counts=groups,
                      draft_width_shapes=shapes, shared_solo_paired_packet_signatures=len(single & paired),
                      gdn_entry=assess_gdn(root, ranks),
                      first_proposals=assess_first_proposals(root, ranks),
                      draft_features=assess_draft_features(root, ranks),
                      draft_query=assess_draft_query(root),
                      target_verifier=target_verifier,
                      target_layers=assess_target_layers(root, target_verifier, ranks),
                      projection_family=assess_projection_family(root, ranks, target_verifier),
                      packet_bundle_sha256=sha256(b''.join(f.read_bytes() for f in files)).hexdigest()),
                 indent=2, allow_nan=False))
