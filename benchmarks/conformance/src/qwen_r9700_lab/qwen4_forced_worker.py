"""Narrow eager Qwen4 worker adapter for native sampling and draft scheduling."""

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
import re

from .diagnostic_contract import DiagnosticError
from .forced_history import ForcedHistory, force_sampler_logits, forced_draft_row


def diagnostic_request_key(request: str):
    # Explicit paired requests bind two prompt indices under their own namespace.
    pair = re.fullmatch(r"cmpl-ie004-(pair-[a-f0-9]{16}-[01])-[a-f0-9]{8}", request)
    if pair:
        return pair[1]
    # Single histories accept only the engine's index zero and request suffix.
    match = re.fullmatch(r"cmpl-ie004-([a-f0-9]{16})-0-[a-f0-9]{8}", request)
    if match:
        return match[1]
    if "ie004-" in request:
        raise DiagnosticError("unrecognized forced-history request identity")
    return None


@dataclass(frozen=True)
class NativeRows:
    request_ids: tuple[str, ...]
    offsets: tuple[int, ...]
    positions: tuple[int, ...]
    consumed: tuple[int, ...]

    def spans(self):
        if (
            len(self.offsets) != len(self.request_ids) + 1
            or self.offsets[0] != 0
            or self.offsets[-1] != len(self.positions)
            or len(self.positions) != len(self.consumed)
            or self.offsets != tuple(sorted(self.offsets))
            or len(set(self.request_ids)) != len(self.request_ids)
        ):
            raise DiagnosticError("native sampler offsets or request ownership are invalid")
        return zip(self.request_ids, self.offsets[:-1], self.offsets[1:], strict=True)


def apply_native_history(logits, rows: NativeRows, histories: Mapping[str, ForcedHistory]):
    active = []
    selected = {}
    for request, start, end in rows.spans():
        history = histories.get(request)
        if history is not None:
            boundary = len(history.prefix) - 1
            while start < end and rows.positions[start] < boundary:
                if history.prefix[rows.positions[start]] != rows.consumed[start]:
                    raise DiagnosticError("native prefill consumed a different history token")
                start += 1
            if start < end:
                selected[request] = history
        if start < end:
            active.append((request, start, end))
    if not selected:
        return 0
    return force_sampler_logits(logits, rows.positions, rows.consumed, active, selected)


def replace_native_drafts(drafts, rows: NativeRows, histories, sampled, counts, vocabulary_size):
    import torch

    updates = []
    for index, (request, start, end) in enumerate(rows.spans()):
        if request not in histories:
            continue
        count = int(counts[index])
        if not 0 <= count <= end - start or count > sampled.shape[1]:
            raise DiagnosticError("committed token count is outside the native row span")
        tokens = sampled[index, :count].tolist()
        replacement = forced_draft_row(
            histories[request], rows.positions[start] if count else 0,
            rows.consumed[start] if count else 0, tokens,
            drafts.shape[1], vocabulary_size,
        )
        updates.append((index, replacement))
    for index, replacement in updates:
        drafts[index].copy_(torch.as_tensor(replacement, dtype=drafts.dtype, device=drafts.device))
    return len(updates)


def diagnostic_batch(input_batch, directory):
    """Read a sealed, request-specific history only for the diagnostic route."""
    from pathlib import Path

    from .diagnostic_contract import authenticate, private_json

    tagged = {}
    for request in input_batch.req_ids:
        key = diagnostic_request_key(request)
        if key is not None:
            plan = private_json(Path(directory) / (key + ".json"))
            authenticate(plan)
            tagged[request] = ForcedHistory(tuple(plan["prefix"]), tuple(plan["suffix"]))
    if not tagged:
        return None
    slots = input_batch.logits_indices
    rows = NativeRows(tuple(input_batch.req_ids), tuple(input_batch.cu_num_logits_np.tolist()),
                      tuple(input_batch.positions[slots].tolist()),
                      tuple(input_batch.input_ids[slots].tolist()))
    return rows, tagged


def capture_raw_logits(logits, rows, histories, destination):
    """Record unmasked post-reduction logits for the tagged token history."""
    import hashlib
    import json
    import os
    from pathlib import Path
    import torch

    if torch.distributed.get_rank() != 0:
        return
    root = Path(destination).parent
    save_window = (root / "score-window-enabled").is_file()
    with Path(destination).open("a") as stream:
        for request, start, end in rows.spans():
            if request not in histories or start == end:
                continue
            matrix = logits[start:end].detach().cpu().contiguous()
            for index, value in enumerate(matrix):
                row = start + index
                raw = value.view(torch.uint8).numpy().tobytes()
                history = histories[request]
                position = rows.positions[row]
                if save_window and len(history.prefix) - 1 <= position < len(history.prefix) + 15:
                    if value.dtype != torch.bfloat16 or value.shape != (248320,):
                        raise DiagnosticError("unexpected score-window vocabulary layout")
                    history.decision(position, rows.consumed[row], value.numel())
                    fd = os.open(root / f"raw-position-{position}.bf16",
                                 os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                    with os.fdopen(fd, "wb") as output:
                        output.write(raw)
                print(json.dumps({
                    "request": request, "history_sha256": histories[request].sha256,
                    "position": rows.positions[row], "consumed": rows.consumed[row],
                    "native_rows_for_request": end - start,
                    "native_batch_rows": len(rows.positions), "native_row_index": row,
                    "dtype": str(value.dtype), "sha256": hashlib.sha256(raw).hexdigest(),
                }), file=stream)


def native_logit_observations(records, history: ForcedHistory, committed_count: int):
    """Validate complete committed post-reduction coverage before comparison."""
    from .diagnostic_contract import Boundary, Observation, integer

    integer(committed_count, minimum=1)
    if committed_count > len(history.suffix):
        raise DiagnosticError("commit exceeds the forced history")
    start = len(history.prefix) - 1
    expected = set(range(start, start + committed_count))
    observed = {}
    for row in records:
        if row["history_sha256"] != history.sha256:
            raise DiagnosticError("raw logit row belongs to a different forced history")
        pos = integer(row["position"])
        if pos not in expected:
            continue
        if pos in observed:
            raise DiagnosticError("multiple raw logit rows for one committed token position")
        history.decision(pos, row["consumed"], max(history.suffix) + 1)
        observation = Observation(pos, Boundary(0, "post-reduction-logits"), row["sha256"])
        observation.document()
        observed[pos] = observation
    if observed.keys() != expected:
        raise DiagnosticError("incomplete raw logit coverage over committed positions")
    return [observed[pos] for pos in sorted(expected)]


BLOCK3_DECODE_SITES = (
    "layer3.attention_input", "qsa.raw-qkv", "qsa.effective-qkv", "qsa.attention-result",
    "qsa.projection-input", "qsa.projection-output", "layer3.attention_result",
    "layer3.mlp_input", "layer3.mlp_result",
)

BLOCK4_DECODE_SITES = (
    "layer4.attention_input", "gdn4.qkvz_raw", "gdn4.qkvz_replayed",
    "gdn4.qkv", "gdn4.a", "gdn4.b", "gdn4.conv", "gdn4.recurrent", "gdn4.z",
    "gdn4.normalized", "layer4.attention_result", "layer4.mlp_input", "layer4.mlp_result",
)

BLOCK10_DECODE_SITES = (
    "layer10.attention_input", "successor.layer10.qkvz_input", "successor.layer10.qkvz_raw",
    "successor.layer10.qkvz_effective", "gdn10.qkv", "gdn10.a", "gdn10.b",
    "gdn10.conv", "gdn10.recurrent", "gdn10.z", "gdn10.normalized",
    "layer10.attention_result", "layer10.mlp_input", "layer10.mlp_result",
)

CARRY_DECODE_SITES = tuple(
    f"carry.{layer:02d}.{field}" for layer in range(11) for field in ("residual", "injection")
)
BLOCK10_HC_SITES = (
    "layer10.attention_hc.residual", "layer10.attention_hc.injection",
    "layer10.mlp_hc.residual_in", "layer10.mlp_hc.attention", "layer10.mlp_hc.injection_in",
    "layer10.mlp_hc.residual_out", "layer10.mlp_hc.injection_out",
)

HC10_DECODE_SITES = (
    "layer10.hc_mix.norm", "layer10.hc_mix.down_packed", "layer10.hc_mix.silu",
    "layer10.hc_mix.up", "layer10.hc_mix.mixed",
)

BLOCK15_DECODE_SITES = (
    "layer15.attention_input", "qsa15.raw-qkv", "qsa15.effective-qkv", "qsa15.main-query",
    "qsa15.selected", "qsa15.attention-result", "qsa15.projection-input", "qsa15.projection-output",
    "layer15.attention_result", "layer15.mlp_input", "layer15.mlp_result",
)
QSA15_OUT_DECODE_SITES = ("qsa15.out_local", "qsa15.out_reduced")
LATE_CARRY_DECODE_SITES = tuple(
    f"carry.{layer:02d}.{field}" for layer in range(11, 16) for field in ("residual", "injection")
)

BLOCK16_DECODE_SITES = (
    "layer16.attention_hc.residual", "layer16.attention_hc.injection", "successor.layer16.qkvz_input",
    "successor.layer16.qkvz_raw", "successor.layer16.qkvz_effective",
    "block16gdn.qkv", "block16gdn.a", "block16gdn.b", "block16gdn.conv",
    "block16gdn.recurrent", "block16gdn.z", "block16gdn.normalized",
    "gdn16.normalized", "gdn16.out_local", "successor.layer16.out_effective", "gdn16.out_reduced",
    "layer16.attention_result", "layer16.mlp_hc.residual_in", "layer16.mlp_hc.attention",
    "layer16.mlp_hc.injection_in", "layer16.mlp_hc.residual_out", "layer16.mlp_hc.injection_out",
    "layer16.mlp_input", "layer16.mlp_result",
)
BLOCK17_DECODE_SITES = (
    "layer17.attention_input", "gdn17.qkvz_raw", "gdn17.qkvz_effective",
    "gdn17.qkv", "gdn17.a", "gdn17.b", "gdn17.conv", "gdn17.recurrent", "gdn17.z",
    "gdn17.normalized", "gdn17.projection_input", "gdn17.out_local", "gdn17.out_reduced",
    "layer17.attention_result", "layer17.mlp_input", "layer17.mlp_result",
)
BLOCK19_DECODE_SITES = (
    "carry.18.residual", "carry.18.injection", "layer19.input", "layer19.after_ple",
    "layer19.attention_residual", "layer19.attention_injection", "layer19.attention_input",
    "qsa19.raw-qkv", "qsa19.effective-qkv", "qsa19.main-query", "qsa19.selected",
    "qsa19.attention-result", "qsa19.projection-input", "qsa19.out_local", "qsa19.out_reduced",
    "qsa19.projection-output", "layer19.attention_result", "layer19.mlp_input", "layer19.mlp_result",
    "carry.19.residual", "carry.19.injection",
)
BLOCK20_21_CARRY_SITES = tuple(
    site for layer in (20, 21) for site in (
        f"layer{layer}.input", f"layer{layer}.attention_input",
        *(f"gdn{layer}.{stage}" for stage in ("qkv", "a", "b", "conv", "recurrent", "z",
                                             "normalized", "out_local", "out_reduced")),
        f"layer{layer}.attention_result", f"layer{layer}.mlp_result",
    )
) + (
    "carry.20.residual", "carry.20.injection",
    "layer21.hc_residual_in", "layer21.hc_block_in", "layer21.hc_injection_in",
    "layer21.hc_residual_out", "layer21.hc_norm",
    "layer21.hc_down", "layer21.hc_injection_out", "layer21.hc_silu", "layer21.hc_up",
)
BLOCK20_21_PROJECTIONS = tuple(
    f"gdn{layer}-{part}" for layer in (20, 21) for part in ("qkvz", "out")
)
BLOCK22_PROJECTIONS = ("gdn22-qkvz", "gdn22-out")
BLOCK22_RAW_SITE = "gdn22.qkvz_raw"
BLOCK20_21_RAW_SITES = ("gdn20.qkvz_raw", "gdn21.qkvz_raw")
BLOCK22_DECODE_SITES = (
    "carry.21.residual", "carry.21.injection", "layer22.input", "layer22.after_ple",
    "layer22.attention_residual", "layer22.attention_injection", "layer22.attention_input",
    "gdn22.qkv", "gdn22.a", "gdn22.b", "gdn22.conv", "gdn22.recurrent", "gdn22.z",
    "gdn22.normalized", "gdn22.out_local", "gdn22.out_reduced",
    "layer22.attention_result", "layer22.mlp_result", "carry.22.residual", "carry.22.injection",
)
BLOCK23_24_PROJECTIONS = ("qsa23-out", "gdn24-qkvz", "gdn24-out")
BLOCK24_RAW_SITE = "gdn24.qkvz_raw"
BLOCK23_24_DECODE_SITES = (
    "layer23.input", "layer23.attention_input", "qsa23.raw-qkv", "qsa23.effective-qkv",
    "qsa23.main-query", "qsa23.selected", "qsa23.attention-result", "qsa23.projection-input",
    "qsa23.out_local", "qsa23.out_reduced", "layer23.attention_result", "layer23.mlp_result",
    "carry.23.residual", "carry.23.injection", "layer24.input", "layer24.attention_input",
    "gdn24.qkv", "gdn24.a", "gdn24.b", "gdn24.conv", "gdn24.recurrent", "gdn24.z",
    "gdn24.normalized", "gdn24.out_local", "gdn24.out_reduced", "layer24.attention_result",
    "layer24.mlp_result", "carry.24.residual", "carry.24.injection",
)
TAIL_CARRY_DECODE_SITES = tuple(
    f"carry.{layer:02d}.{field}" for layer in range(25, 32) for field in ("residual", "injection")
)
BLOCK31_DECODE_SITES = (
    "layer31.attention_input", "qsa31.raw-qkv", "qsa31.effective-qkv",
    "qsa31.main-query", "qsa31.selected", "qsa31.attention-result", "qsa31.projection-input",
    "qsa31.out_local", "qsa31.projection-output", "layer31.attention_result", "layer31.mlp_input",
)
BLOCK31_PROJECTIONS = ("qsa31", "qsa31-out")
BLOCK17_CARRY_SITES = ("carry.16.residual", "carry.16.injection", "carry.17.residual", "carry.17.injection")

_first_decode = None


_decode_panel = None
_hc0_panel_operands = None
_ple_panel_operands = None
_qsa7_panel_root = None
HC0_OPERAND_POSITIONS = (52, 53, 54)
_DECODER_PANEL_SITES = ("embedding", *(f"exit.{layer:02d}" for layer in range(40)),
                        "final.multistream", "final.sample")
_HEAD_PANEL_SITES = ("head.input", "head.local")
ATTN_HC0_PANEL_SITES = tuple(
    f"successor.layer0.{site}" for site in ("layer_input", "mix_input", "hc_norm", "hc_packed",
                                         "hc_down", "hc_silu", "hc_up")
)

EARLY_CARRY_PLE_PANEL_SITES = (
    "successor.layer0.mlp.attention_injection", "successor.layer0.mlp.residual_out",
    "successor.layer0.mlp.injection", "carry.00.residual", "carry.00.injection",
    "layer1.carried_residual", "layer1.carried_block", "layer1.carried_injection",
    "ple1.before", "ple1.embedding", "ple1.packed_kv", "ple1.effective_kv",
    "ple1.gated", "ple1.conv_input", "ple1.after", "layer1.attention_input",
    *(f"gdn1.{stage}" for stage in ("qkv", "a", "b", "conv", "recurrent", "z",
                                    "normalized", "out_local", "out_reduced")),
    "layer1.attention_result", "layer1.mlp_input", "layer1.mlp_result",
    *(f"carry.{layer:02d}.{field}" for layer in range(1, 9) for field in ("residual", "injection")),
)
QSA7_PANEL_SITES = (
    "layer7.input", "successor.layer7.carried_block", "successor.layer7.carried_injection",
    "layer7.attention_input",
    *(f"qsa7.{stage}" for stage in ("input", "raw-qkv", "effective-qkv",
                                    "attention-result", "projection-input", "projection-output")),
    "layer7.attention_result", "layer7.mlp_input", "layer7.mlp_result",
)
GDN_FAMILY_PANEL_LAYERS = (4, 5, 6, 9, 10, 12, 14)
GDN_FAMILY_PANEL_SITES = tuple(
    site for layer in GDN_FAMILY_PANEL_LAYERS for site in (
        f"layer{layer}.attention_input",
        *(f"gdn{layer}.{stage}" for stage in ("qkv", "a", "b", "conv", "recurrent", "z",
                                             "normalized", "out_local", "out_reduced")),
        f"layer{layer}.attention_result", f"layer{layer}.mlp_input", f"layer{layer}.mlp_result",
    )
)
POST_PACKED_FRONTIER_SITES = (
    "layer3.input", "successor.layer3.carried_block", "successor.layer3.carried_injection",
    "layer3.attention_input",
    *(f"qsa.{stage}" for stage in ("input", "raw-qkv", "effective-qkv", "attention-result",
                                   "projection-input", "out_local", "out_reduced", "projection-output")),
    "layer3.attention_result", "layer3.mlp_input", "layer3.mlp_result",
    "layer17.attention_input",
    *(f"gdn17.{stage}" for stage in ("qkv", "a", "b", "conv", "recurrent", "z",
                                     "normalized", "out_local", "out_reduced")),
    "layer17.attention_result", "layer17.mlp_input", "layer17.mlp_result",
)
RESIDUAL_FRONTIER_SITES = (
    "layer15.input", "layer15.attention_input", "qsa15.selected", "qsa15.main-query",
    *(f"qsa15.{stage}" for stage in ("input", "raw-qkv", "effective-qkv", "attention-result",
                                     "projection-input", "out_local", "out_reduced", "projection-output")),
    "layer15.attention_result", "layer15.mlp_input", "layer15.mlp_result", "gdn17.qkvz_raw",
)
COMBINED_FRONTIER_SITES = (
    "layer5.input", "successor.layer5.carried_block", "successor.layer5.carried_injection",
    *(f"layer5.mlp_hc.{stage}" for stage in ("residual_in", "injection_in", "residual_out", "injection_out")),
    "layer18.attention_input",
    *(f"gdn18.{stage}" for stage in ("qkv", "a", "b", "conv", "recurrent", "z",
                                     "normalized", "out_local", "out_reduced")),
    "layer18.mlp_result",
)
MOE5_FRONTIER_SITES = tuple(
    f"mlp5.{name}" for name in ("routed_input", "router_logits", "routed_output", "shared_output")
)
MOE28_OPERATOR_SITES = (
    "mlp28.routed_output", "mlp28.shared_gate_up", "mlp28.shared_down_input",
    "mlp28.shared_down", "mlp28.shared_gate",
)
MOE28_TRACE_SITES = (
    "mlp28.input", "mlp28.router_logits", "mlp28.shared_output",
    "mlp28.experts_input", "mlp28.experts_output",
)
HC35_GROUPED_SITES = tuple(
    f"layer35.mlp_hc_{site}" for site in (
        "residual_in", "block_in", "injection_in", "residual_out", "norm",
        "down", "injection_out", "silu", "up", "mixed",
    )
)


def grouped_moe_sites(layer):
    return tuple(f"mlp{layer}.{site}" for site in (
        "input", "router_logits", "routed_output", "shared_output",
        "shared_gate_up", "shared_down_input", "shared_down", "shared_gate",
    ))


def grouped_qsa_sites(layer):
    return tuple(f"qsa{layer}.{site}" for site in (
        "input", "raw-qkv", "effective-qkv", "attention-result",
        "projection-input", "out_local", "projection-output",
    ))


TAIL_RESIDUAL_GROUPED_SITES = tuple(
    f"carry.{layer:02d}.{field}" for layer in range(32, 39) for field in ("residual", "injection")
)


def gdn_residual_sites(layer):
    return (
        *(f"layer{layer}.attn_hc_{site}" for site in (
            "residual_in", "block_in", "injection_in", "residual_out", "norm",
            "down", "injection_out", "silu", "up", "mixed",
        )),
        *(f"gdn{layer}.{site}" for site in ("qkv", "a", "b", "conv", "recurrent", "z", "normalized",
                                       "out_local", "out_reduced")),
        *(f"layer{layer}.mlp_hc_{site}" for site in (
            "residual_in", "block_in", "injection_in", "residual_out", "norm",
            "down", "injection_out", "silu", "up", "mixed",
        )),
    )


BLOCK38_RESIDUAL_SITES = gdn_residual_sites(38)
BLOCK36_SUCCESSOR_SITES = ("gdn36.qkvz_raw", *gdn_residual_sites(36))


ATTN_HC39_GROUPED_SITES = tuple(
    f"layer39.attn_hc_{site}" for site in (
        "residual_in", "block_in", "injection_in", "residual_out", "norm",
        "down_packed", "down", "injection_out", "silu", "up", "mixed",
    )
)


def block21_successor_sites():
    return (
        "layer21.input", "layer21.carried_block", "layer21.carried_injection",
        *(f"layer21.hc_{site}" for site in (
            "residual_in", "block_in", "injection_in", "residual_out", "norm", "down_packed",
            "down", "injection_out", "silu", "up",
        )),
        *(f"mlp21.{site}" for site in ("experts_input", "router_logits", "routed_output", "shared_output",
                                      "shared_gate_up", "shared_down_input", "shared_down", "shared_gate")),
    )


def grouped_block39_sites():
    return grouped_qsa_sites(39) + tuple(
        f"hc39.{site}" for site in ("residual_in", "block_in", "injection_in", "residual_out",
                                   "norm", "down", "silu", "up", "mixed")
    ) + grouped_moe_sites(39)


GDN30_TRACE_SITES = (
    "layer30.attention_input", "gdn30.qkvz_raw", "gdn30.qkv", "gdn30.a", "gdn30.b",
    "gdn30.conv", "gdn30.recurrent", "gdn30.z", "gdn30.normalized", "gdn30.out_local",
    "gdn30.out_reduced", "layer30.attention_result", "layer30.mlp_input", "layer30.mlp_result",
)
GDN28_TRACE_SITES = (
    "layer28.attention_input", "gdn28.qkvz_raw", "gdn28.qkv", "gdn28.conv", "gdn28.recurrent",
    "gdn28.normalized", "gdn28.out_local", "gdn28.out_reduced", "layer28.mlp_result",
)
QSA27_GDN21_TRACE_SITES = (
    "layer27.attention_input", "qsa27.raw-qkv", "qsa27.projection-input",
    "qsa27.out_local", "qsa27.out_reduced", "layer21.attention_input", "gdn21.qkvz_raw",
    "gdn21.qkv", "gdn21.conv", "gdn21.recurrent", "gdn21.normalized",
    "gdn21.out_local", "gdn21.out_reduced",
)
SUCCESSOR_STATE_TRACE_SITES = (
    "layer19.input", "layer19.attention_input", "qsa19.raw-qkv", "qsa19.projection-input",
    "qsa19.out_local", "qsa19.out_reduced", "layer19.mlp_result",
    "layer25.input", "layer25.attention_input", "gdn25.qkv", "gdn25.conv", "gdn25.recurrent",
    "gdn25.normalized", "gdn25.out_local", "gdn25.out_reduced",
)
SUCCESSOR_OUTPUT_TRACE_SITES = (
    "gdn17.projection_input", "layer6.input", "layer6.attention_input",
    "layer6.attention_result", "layer6.mlp_input", "layer6.mlp_result",
    "gdn6.qkv", "gdn6.conv", "gdn6.recurrent", "gdn6.normalized",
    "gdn6.out_local", "gdn6.out_reduced", "layer23.input", "qsa23.input",
    "qsa23.raw-qkv", "qsa23.projection-input", "qsa23.out_local", "qsa23.out_reduced",
)
SHARED5_INTERNAL_SITES = ("shared5.gate_up", "shared5.down_input", "shared5.down", "shared5.gate")
GDN20_FRONTIER_SITES = (
    "layer20.attention_input", "gdn20.qkvz_raw",
    *(f"gdn20.{stage}" for stage in ("qkv", "a", "b", "conv", "recurrent", "z",
                                     "normalized", "out_local", "out_reduced")),
    "layer20.attention_result", "layer20.mlp_input", "layer20.mlp_result",
)
LAYER2_CARRY_PANEL_SITES = ("layer2.input", "layer2.prior_block", "layer2.prior_injection")
GDN_FAMILY_STATE_SITE = "gdn14.entry_state"
QSA7_LOCAL_PANEL_SITES = ("qsa7.out_local", "qsa7.out_effective")
EARLY_GDN_PANEL_SITES = (
    "successor.layer0.attention_input", "gdn0.qkvz_raw", "gdn0.ba_raw",
    *(f"gdn0.{stage}" for stage in ("qkv", "a", "b", "conv", "recurrent", "z", "normalized",
                                    "out_local", "out_reduced")),
    "successor.layer0.attention_result", "successor.layer0.mlp.input",
    "layer2.attention_input",
    *(f"gdn.{stage}" for stage in ("qkv", "a", "b", "conv", "recurrent", "z", "normalized",
                                   "out_local", "out_reduced")),
    "layer2.attention_result", "layer2.mlp_input", "layer2.mlp_result",
    "layer8.attention_input",
    *(f"gdn8.{stage}" for stage in ("qkv", "a", "b", "conv", "recurrent", "z", "normalized",
                                    "out_local", "out_reduced")),
    "layer8.attention_result", "layer8.mlp_input", "layer8.mlp_result",
)



_successor_head_panel = None


@contextmanager
def decode_panel_trace(batch, graph_mode, history_directory, root, phase):
    """Capture every scored focal row with the existing decoder and vocabulary taps."""
    global _decode_panel, _hc0_panel_operands, _ple_panel_operands, _qsa7_panel_root, _successor_head_panel
    if not ((root / "first-decode-enabled").is_file() and (root / "first-decode-panel-enabled").is_file()):
        yield
        return
    import hashlib
    import torch
    import torch.distributed as dist

    from .diagnostic_contract import write_private

    forced = diagnostic_batch(batch, history_directory)
    if forced is None:
        yield
        return
    rows, histories = forced
    digest = (root / "first-decode-history").read_text().strip()
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise DiagnosticError("Invalid score-window history selector")
    spans = [(histories[owner], start, end) for owner, start, end in rows.spans()
             if owner in histories and histories[owner].sha256 == digest]
    if not spans:
        yield
        return
    if len(spans) != 1 or len(histories) != len(rows.request_ids) or _decode_panel is not None:
        raise DiagnosticError("Score-window trace lost authenticated request ownership")
    history, start, end = spans[0]
    selected = [slot for slot in range(start, end)
                if len(history.prefix) - 1 <= rows.positions[slot] < len(history.prefix) + 15]
    if not selected:
        yield
        return
    if graph_mode != "NONE" or batch.num_tokens != batch.num_tokens_after_padding or dist.get_world_size() != 2:
        raise DiagnosticError("Score-window trace requires two unpadded eager ranks")
    indices = tuple(slot if phase == "head" else int(batch.logits_indices[slot]) for slot in selected)
    width = len(rows.positions) if phase == "head" else batch.num_tokens
    if len(set(indices)) != len(indices) or any(not 0 <= idx < width for idx in indices):
        raise DiagnosticError("Score-window trace has invalid physical coordinates")
    for slot in selected:
        history.decision(rows.positions[slot], rows.consumed[slot], max(history.suffix) + 1)
    sites = _HEAD_PANEL_SITES if phase == "head" else _DECODER_PANEL_SITES
    if (phase == "decoder" and all(rows.positions[slot] >= len(history.prefix) for slot in selected)
            and (root / "first-decode-panel-early-gdn").is_file()):
        sites += EARLY_GDN_PANEL_SITES
        if (root / "first-decode-panel-hc0").is_file():
            sites += ATTN_HC0_PANEL_SITES
        if (root / "first-decode-panel-shared13-later").is_file():
            sites += tuple(f"later_mlp{layer}.{part}" for layer in (1, 3) for part in
                           ("router", "routed_input", "routed_output", "shared_input", "shared_gate_up",
                            "shared_down_input", "shared_down", "shared_gate", "shared_result"))
        if (root / "first-decode-panel-gdn37-position52").is_file():
            sites += tuple(f"frontier37.{part}" for part in
                           ("residual", "block", "injection", "attention_input", "attention_return", "mlp_input"))
            sites += tuple(f"gdn37.{part}" for part in
                           ("qkvz_raw", "qkv", "a", "b", "conv", "recurrent", "normalized", "out_local", "out_reduced"))
        if (root / "first-decode-panel-gdn32-position52").is_file():
            sites += tuple(f"frontier32.{part}" for part in
                           ("residual", "block", "injection", "attention_input", "attention_return", "mlp_input"))
            sites += tuple(f"gdn32.{part}" for part in
                           ("qkvz_raw", "qkv", "a", "b", "conv", "recurrent", "normalized", "out_local", "out_reduced"))
        if (root / "first-decode-panel-mlp-hc0-operands").is_file():
            sites += tuple(f"successor.layer0.mlp.{part}" for part in
                           ("pre_combine", "norm", "packed", "down", "silu", "up"))
        if (root / "first-decode-panel-early-carry-ple").is_file():
            sites += EARLY_CARRY_PLE_PANEL_SITES
        if (root / "first-decode-panel-qsa7").is_file():
            sites += QSA7_PANEL_SITES
            if (root / "first-decode-panel-qsa7-local").is_file():
                sites += QSA7_LOCAL_PANEL_SITES
        if (root / "first-decode-panel-gdn-family.json").is_file():
            sites += GDN_FAMILY_PANEL_SITES + LAYER2_CARRY_PANEL_SITES
        if (root / "first-decode-panel-post-packed.json").is_file():
            sites += POST_PACKED_FRONTIER_SITES
        if (root / "first-decode-panel-residual-frontiers.json").is_file():
            sites += RESIDUAL_FRONTIER_SITES
        if (root / "first-decode-panel-combined-frontiers.json").is_file():
            sites += COMBINED_FRONTIER_SITES
        if (root / "first-decode-panel-moe5-gdn18.json").is_file():
            sites += MOE5_FRONTIER_SITES + ("gdn18.qkvz_stock",)
        if (root / "first-decode-panel-qsa15-packed-causal").is_file():
            sites += SHARED5_INTERNAL_SITES
        if (root / "first-decode-panel-shared5-gate-up-causal").is_file():
            sites += ("shared5.gate_up_effective",)
        if (root / "first-decode-panel-shared5-gdn20.json").is_file():
            sites += GDN20_FRONTIER_SITES
        if (root / "first-decode-panel-successor-outputs.json").is_file():
            sites += SUCCESSOR_OUTPUT_TRACE_SITES
        if (root / "first-decode-panel-qsa23-gdn6-operands.json").is_file():
            sites += ("gdn6.qkvz_raw",)
        if (root / "qsa23-gdn6-causal-baseline.json").is_file():
            sites += ("qsa23.effective_qkv_causal", "qsa23.effective_out_causal")
        if (root / "first-decode-panel-successor-state.json").is_file():
            sites += SUCCESSOR_STATE_TRACE_SITES
        if (root / "first-decode-panel-successor-operands.json").is_file():
            sites += ("gdn25.qkvz_raw",)
        if (root / "first-decode-panel-qsa27-gdn21.json").is_file():
            sites += QSA27_GDN21_TRACE_SITES
        if (root / "first-decode-panel-gdn21-gdn28.json").is_file():
            sites += GDN28_TRACE_SITES
        if (root / "gdn28-out-causal-baseline.json").is_file():
            sites += ("gdn28.effective_out_causal",)
        if (root / "first-decode-panel-gdn21-recurrence.json").is_file():
            sites += MOE28_TRACE_SITES
        if (root / "first-decode-panel-moe28-operators.json").is_file():
            sites += MOE28_OPERATOR_SITES
        if (root / "shared28-gate-up-causal-baseline.json").is_file():
            sites += ("mlp28.shared_gate_up_effective",)
        if (root / "first-decode-panel-gdn30-operators.json").is_file():
            sites += GDN30_TRACE_SITES
        if (root / "gdn30-causal-baseline.json").is_file():
            sites += ("gdn30.effective_qkvz_causal", "gdn30.effective_out_causal")
        for layer in (30, 35, 36):
            if (root / f"first-decode-panel-moe{layer}-operators.json").is_file():
                sites += grouped_moe_sites(layer)
        for layer in (31, 35):
            if (root / f"first-decode-panel-qsa{layer}-operators.json").is_file():
                sites += grouped_qsa_sites(layer)
        if (root / "first-decode-panel-hc35-operators.json").is_file():
            sites += HC35_GROUPED_SITES
        if (root / "first-decode-panel-hc35-packed.json").is_file():
            sites += ("layer35.mlp_hc_down_packed",)
        if (root / "hc35-packed-causal-baseline.json").is_file():
            sites += ("layer35.mlp_hc_down_effective",)
        if (root / "first-decode-panel-block39-operators.json").is_file():
            sites += grouped_block39_sites()
        if (root / "first-decode-panel-attn-hc39-operators.json").is_file():
            sites += ATTN_HC39_GROUPED_SITES
        if (root / "first-decode-panel-tail-residual.json").is_file():
            sites += TAIL_RESIDUAL_GROUPED_SITES
        if (root / "first-decode-panel-block38-residual.json").is_file():
            sites += BLOCK38_RESIDUAL_SITES
        if (root / "first-decode-panel-block36-successor.json").is_file():
            sites += BLOCK36_SUCCESSOR_SITES
        if (root / "gdn36-successor-output-baseline.json").is_file():
            sites += ("gdn36.successor_out_effective",)
        if (root / "shared36-gate-up-causal-baseline.json").is_file():
            sites += ("mlp36.shared_gate_up_effective",)
        if (root / "first-decode-panel-attn-hc19-position52.json").is_file():
            sites += (
                "layer19.carried_block", "layer19.carried_injection", "layer19.after_ple",
                "layer19.attention_residual", "layer19.attention_injection", "attn_hc19.down_packed",
                *(f"attn_hc19.{site}" for site in ("residual_out", "norm", "injection_out", "down",
                                                    "down_replayed", "silu", "up", "effective_up", "mixed")),
            )
        if (root / "first-decode-panel-mlp14-position52.json").is_file():
            sites += tuple(f"mlp14.{site}" for site in (
                "experts_input", "router_logits", "routed_output", "shared_output",
                "shared_gate_up", "shared_down_input", "shared_down", "shared_gate",
            ))
        if (root / "first-decode-panel-block21-successor-operators.json").is_file():
            sites += block21_successor_sites()
        if (root / "shared21-gate-up-causal-baseline.json").is_file():
            sites += ("mlp21.shared_gate_up_effective",)
        if (root / "gdn25-successor-z-baseline.json").is_file():
            sites += ("gdn25.successor_z_effective",)
        if (root / "gdn28-successor-packed-baseline.json").is_file():
            sites += ("gdn28.successor_packed_effective",)
        if (root / "qsa31-successor-causal-baseline.json").is_file():
            sites += ("qsa31.successor_packed_effective",)
        if (root / "qsa39-successor-causal-baseline.json").is_file():
            sites += ("qsa39.successor_packed_effective",)
        if (root / "gdn38-output-causal-baseline.json").is_file():
            sites += ("gdn38.out_effective",)
        if (root / "qsa31-packed-causal-baseline.json").is_file():
            sites += ("qsa31.effective_qkv_causal",)
        if (root / "shared30-gate-up-causal-baseline.json").is_file():
            sites += ("mlp30.shared_gate_up_effective",)
        if (root / "later-projections-causal-baseline.json").is_file():
            sites += ("qsa27.effective_qkv_causal", "qsa27.effective_out_causal", "gdn21.effective_qkvz_causal")
        if (root / "successor-projections-causal-baseline.json").is_file():
            sites += ("qsa19.effective_qkv_causal", "qsa19.effective_out_causal", "gdn25.effective_qkvz_causal")
        if (root / "gdn17-out-pos51-baseline.json").is_file():
            sites += ("gdn17.out_pos51_effective",)
    frames = {}
    state_entries = {}
    state_scope = None
    if (phase == "decoder" and all(rows.positions[slot] >= len(history.prefix) for slot in selected)
            and (root / "first-decode-panel-gdn-state").is_file()):
        owner = rows.positions[start]
        slot = next(i for i, (_, begin, _) in enumerate(rows.spans()) if begin == start)
        state_scope = (len(rows.request_ids), slot, owner, int(batch.logits_indices[start]),
                       int(batch.logits_indices[end - 1]) + 1)
    operand_frames = {
        rows.positions[slot]: (index, {})
        for slot, index in zip(selected, indices, strict=True)
        if rows.positions[slot] in HC0_OPERAND_POSITIONS
    } if phase == "decoder" and (root / "first-decode-panel-hc0-operands").is_file() else {}
    _hc0_panel_operands = (width, operand_frames, root) if operand_frames else None
    ple_operands = {} if (
        phase == "decoder" and all(rows.positions[slot] >= len(history.prefix) for slot in selected)
        and (root / "first-decode-panel-ple-operands").is_file()
    ) else None
    _ple_panel_operands = (
        width, indices, tuple(rows.positions[slot] for slot in selected), ple_operands, root,
    ) if ple_operands is not None else None
    _qsa7_panel_root = root if QSA7_LOCAL_PANEL_SITES[0] in sites else None
    family_state = state_scope is not None and (root / "first-decode-panel-gdn14-state").is_file()
    if family_state:
        state_entries[14] = None
    capture_gdn6_entry = (state_scope is not None and state_scope[2] == 49
                          and (root / "first-decode-panel-successor-state.json").is_file())
    if capture_gdn6_entry:
        state_entries[6] = None
    capture_gdn_entries = tuple(
        layer for layer in (10, 20) if state_scope is not None and state_scope[2] == 49
        and (root / f"first-decode-panel-gdn{layer}-recurrence.json").is_file()
    )
    if state_scope is not None and (root / "first-decode-panel-gdn45-later").is_file():
        wave = state_scope[2]
        capture_gdn_entries += tuple(layer for layer, waves in ((4, (53, 57, 61)), (5, (53,))) if wave in waves)
    for layer in capture_gdn_entries:
        state_entries[layer] = None
    capture_gdn21_entry = (state_scope is not None and state_scope[2] == 49
                           and (root / "first-decode-panel-gdn21-gdn28.json").is_file())
    if capture_gdn21_entry:
        state_entries[21] = None
    capture_gdn1_entry = (state_scope is not None and state_scope[2] in (53, 57, 61)
                          and (root / "first-decode-panel-gdn1-recurrence.json").is_file())
    if capture_gdn1_entry:
        state_entries[1] = None
    capture_gdn32_entry = (state_scope is not None and state_scope[2] == 49
                           and (root / "first-decode-panel-gdn32-recurrence.json").is_file())
    if capture_gdn32_entry:
        state_entries[32] = None
    capture_gdn36_entry = (state_scope is not None and state_scope[2] == 49
                           and (root / "first-decode-panel-gdn36-recurrence.json").is_file())
    if capture_gdn36_entry:
        state_entries[36] = None
    if phase == "head":
        plans = {
            48: "head48-canonical",
            50: "successor-head-canonical",
            51: "head51-canonical",
            52: "head52-canonical",
        }
        corrections = []
        for slot, index in zip(selected, indices, strict=True):
            position = rows.positions[slot]
            name = plans.get(position)
            if name is not None and (root / f"{name}.json").is_file():
                if position == 48:
                    valid = index == 0 and width in (1, 2) and indices == (0,)
                else:
                    valid = index == position - 49 and width in (4, 8) and indices == (0, 1, 2, 3)
                if not valid:
                    raise DiagnosticError("Vocabulary replay lost its authenticated geometry")
                corrections.append((position, index, name))
        if corrections:
            _successor_head_panel = (root, width, corrections)
    _decode_panel = (width, indices, sites, frames, state_scope, state_entries)
    try:
        yield
    finally:
        _decode_panel = None
        _successor_head_panel = None
        _hc0_panel_operands = None
        _ple_panel_operands = None
        _qsa7_panel_root = None
    if frames.keys() != set(sites):
        raise DiagnosticError(f"Score-window trace missing sites: {sorted(set(sites) - frames.keys())}")
    rank = dist.get_rank()
    if operand_frames:
        import os

        for pos, (_, projections) in operand_frames.items():
            expected = {"down", "up"}
            if (root / "first-decode-panel-mlp-hc0-operands").is_file():
                expected.update(("mlp-down", "mlp-up"))
            if projections.keys() != expected:
                raise DiagnosticError("Block 0 HyperConnection operand capture is incomplete")
            path = root / f"first-decode-panel-hc0-operands-position-{pos}-rank-{rank}.pt"
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as stream:
                torch.save(projections, stream)
    if state_scope is not None:
        if family_state:
            layer14 = state_entries.pop(14)
            if layer14 is None:
                raise DiagnosticError(f"Score-window GDN observer missed {GDN_FAMILY_STATE_SITE}")
            write_private(root / f"first-decode-panel-gdn14-state-position-{state_scope[2]}-rank-{rank}.json", dict(
                rank=rank, position=state_scope[2], history_sha256=history.sha256, state=layer14,
            ))
        if capture_gdn6_entry:
            layer6 = state_entries.pop(6)
            if layer6 is None:
                raise DiagnosticError("Focal Block 6 state read was not observed")
            write_private(root / f"first-decode-panel-gdn6-state-position-49-rank-{rank}.json", dict(
                rank=rank, position=49, history_sha256=history.sha256, state=layer6,
            ))
        for layer in capture_gdn_entries:
            entry = state_entries.pop(layer)
            if entry is None:
                raise DiagnosticError(f"Focal Block {layer} state read was not observed")
            write_private(root / f"first-decode-panel-gdn{layer}-state-position-{state_scope[2]}-rank-{rank}.json", dict(
                rank=rank, position=state_scope[2], history_sha256=history.sha256, state=entry,
            ))
        if capture_gdn21_entry:
            layer21 = state_entries.pop(21)
            if layer21 is None:
                raise DiagnosticError("Focal Block 21 state read was not observed")
            write_private(root / f"first-decode-panel-gdn21-state-position-49-rank-{rank}.json", dict(
                rank=rank, position=49, history_sha256=history.sha256, state=layer21,
            ))
        if capture_gdn1_entry:
            entry = state_entries.pop(1)
            if entry is None:
                raise DiagnosticError("Focal Block 1 state read was not observed")
            write_private(root / f"first-decode-panel-gdn1-state-position-{state_scope[2]}-rank-{rank}.json", dict(
                rank=rank, position=state_scope[2], history_sha256=history.sha256, state=entry,
            ))
        if capture_gdn32_entry:
            entry = state_entries.pop(32)
            if entry is None:
                raise DiagnosticError("Focal Block 32 state read was not observed")
            write_private(root / f"first-decode-panel-gdn32-state-position-{state_scope[2]}-rank-{rank}.json", dict(
                rank=rank, position=state_scope[2], history_sha256=history.sha256, state=entry,
            ))
        if capture_gdn36_entry:
            entry = state_entries.pop(36)
            if entry is None:
                raise DiagnosticError("Focal Block 36 state read was not observed")
            write_private(root / f"first-decode-panel-gdn36-state-position-{state_scope[2]}-rank-{rank}.json", dict(
                rank=rank, position=state_scope[2], history_sha256=history.sha256, state=entry,
            ))
        if state_entries.keys() != {0, 2}:
            raise DiagnosticError("Score-window state capture did not cover both selected GDN layers")
        position = state_scope[2]
        write_private(root / f"first-decode-panel-gdn-state-position-{position}-rank-{rank}.json", dict(
            rank=rank, position=position, history_sha256=history.sha256, layers=state_entries,
        ))
    if ple_operands is not None and ple_operands.keys() != {"input", "output", "weight_sha256"}:
        raise DiagnosticError("Score-window PLE operands were not captured")
    for ordinal, slot in enumerate(selected):
        position = rows.positions[slot]
        if ple_operands is not None:
            import os

            path = root / f"first-decode-panel-ple-operands-position-{position}-rank-{rank}.pt"
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as stream:
                torch.save(dict(input=ple_operands["input"][ordinal].clone(),
                                output=ple_operands["output"][ordinal].clone(),
                                weight_sha256=ple_operands["weight_sha256"]), stream)
        fingerprints = {}
        for site, values in frames.items():
            value = values[ordinal].cpu()
            fingerprints[site] = dict(
                dtype=str(value.dtype), shape=list(value.shape),
                sha256=hashlib.sha256(value.view(torch.uint8).numpy()).hexdigest(),
            )
        prefill_head = position == len(history.prefix) - 1 and (root / "first-decode-panel-prefill-head").is_file()
        successor_head = position == len(history.prefix) + 1 and (root / "first-decode-panel-successor-head").is_file()
        second_head = position == len(history.prefix) + 2 and (root / "first-decode-panel-head51").is_file()
        third_head = position == len(history.prefix) + 3 and (root / "first-decode-panel-head52").is_file()
        if phase == "head" and (prefill_head or successor_head or second_head or third_head):
            import os

            hidden = frames["head.input"][ordinal:ordinal + 1].cpu().contiguous()
            local = frames["head.local"][ordinal:ordinal + 1].cpu().contiguous()
            if (hidden.shape != (1, 2048) or local.shape != (1, 124160)
                    or hidden.dtype != torch.bfloat16 or local.dtype != torch.bfloat16):
                raise DiagnosticError("Score-window vocabulary operands changed shape or dtype")
            path = root / f"first-decode-panel-head-operands-position-{position}-rank-{rank}.pt"
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as stream:
                torch.save(dict(hidden=hidden, local=local), stream)
        write_private(root / f"first-decode-panel-{phase}-position-{position}-rank-{rank}.json", dict(
            rank=rank, history_sha256=history.sha256, position=position, request_rows=end - start,
            native_rows=width, index=indices[ordinal], boundaries=fingerprints,
        ))


@contextmanager
def first_decode_trace(batch, graph_mode, history_directory, evidence_directory, *, phase="decoder"):
    from pathlib import Path

    root = Path(evidence_directory)
    with decode_panel_trace(batch, graph_mode, history_directory, root, phase):
        with first_decode_row_trace(batch, graph_mode, history_directory, evidence_directory, phase=phase):
            yield


@contextmanager
def first_decode_row_trace(batch, graph_mode, history_directory, evidence_directory, *, phase="decoder"):
    """Capture one authenticated row on the first decode wave, outside graphs."""
    from pathlib import Path
    from .diagnostic_contract import write_private

    global _first_decode
    root = Path(evidence_directory)
    forced = diagnostic_batch(batch, history_directory) if (root / "first-decode-enabled").is_file() else None
    if forced is None:
        yield
        return
    rows, histories = forced
    selector = root / "first-decode-history"
    if selector.is_file():
        digest = selector.read_text().strip()
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise DiagnosticError("invalid first-decode history selector")
        spans = [(request, start, end) for request, start, end in rows.spans()
                 if request in histories and histories[request].sha256 == digest]
        if not spans:
            yield
            return
    else:
        spans = list(rows.spans()) if len(histories) == 1 else []
    if len(spans) != 1 or len(histories) != len(rows.request_ids):
        raise DiagnosticError("first-decode trace requires one selected owner and all histories sealed")
    request, start, end = spans[0]
    history = histories[request]
    selected = [i for i in range(start, end) if rows.positions[i] == len(history.prefix)]
    if not selected:
        yield
        return
    if len(selected) != 1 or graph_mode != "NONE" or batch.num_tokens != batch.num_tokens_after_padding:
        raise DiagnosticError("first-decode trace requires an exact eager row")
    if _first_decode is not None:
        raise DiagnosticError("nested first-decode trace")
    position = selected[0]
    history.decision(rows.positions[position], rows.consumed[position], max(history.suffix) + 1)
    index = position if phase == "head" else int(batch.logits_indices[position])
    physical_rows = len(rows.positions) if phase == "head" else batch.num_tokens
    if not 0 <= index < physical_rows:
        raise DiagnosticError("first-decode trace row is outside the physical geometry")

    import hashlib
    import torch
    import torch.distributed as dist

    if dist.get_world_size() != 2:
        raise DiagnosticError("first-decode trace requires two ranks")
    frames = {}
    weights = {} if phase == "head" and (root / "first-decode-operands-enabled").is_file() else None
    block3 = phase == "decoder" and (root / "first-decode-block3-enabled").is_file()
    causal = block3 and (root / "first-decode-qkv-causal").is_file()
    block4 = causal and (root / "first-decode-block4-enabled").is_file()
    capture_kind = None
    if block3 and (root / "first-decode-qkv-enabled").is_file():
        capture_kind = "qkv"
    if block4 and (root / "first-decode-qkvz-enabled").is_file():
        capture_kind = "qkvz"
    additional = BLOCK4_DECODE_SITES if block4 else ()
    if block4 and (root / "first-decode-block10-enabled").is_file():
        additional += BLOCK10_DECODE_SITES
        if (root / "first-decode-qkvz10-enabled").is_file():
            capture_kind = "qkvz10"
    if block4 and (root / "first-decode-carry-enabled").is_file():
        additional += CARRY_DECODE_SITES + BLOCK10_HC_SITES
    if block4 and (root / "first-decode-hc10-enabled").is_file():
        additional += HC10_DECODE_SITES
        if (root / "first-decode-hc10-causal").is_file():
            additional += ("layer10.hc_mix.down_effective",)
        capture_kind = "hc10"
    block15 = block4 and (root / "first-decode-block15-enabled").is_file()
    if block15:
        additional += BLOCK15_DECODE_SITES + LATE_CARRY_DECODE_SITES
    qsa15_out = block15 and (root / "first-decode-qsa15-out-enabled").is_file()
    if qsa15_out:
        additional += QSA15_OUT_DECODE_SITES
        if (root / "first-decode-qsa15-out-causal").is_file():
            additional += ("qsa15.out_effective",)
    block17 = qsa15_out and (root / "first-decode-block17-enabled").is_file()
    if block17:
        additional += BLOCK17_DECODE_SITES + BLOCK17_CARRY_SITES
    block16 = block17 and (root / "first-decode-block16-enabled").is_file()
    if block16:
        additional += BLOCK16_DECODE_SITES
        if (root / "first-decode-gdn16-out-causal").is_file():
            additional += ("gdn16.out_canonical",)
    block19 = block16 and (root / "first-decode-block19-enabled").is_file()
    if block19:
        additional += BLOCK19_DECODE_SITES
        if (root / "first-decode-qsa19-out-causal").is_file():
            additional += ("qsa19.out_effective",)
    if block19 and (root / "first-decode-block22-enabled").is_file():
        additional += BLOCK22_DECODE_SITES
        if (root / "first-decode-gdn22-operands").is_file():
            additional += (BLOCK22_RAW_SITE,)
            if (root / "first-decode-gdn22-qkvz-solo-causal").is_file():
                additional += ("gdn22.qkvz_stock_solo",)
                if (root / "first-decode-gdn22-out-causal").is_file():
                    additional += ("gdn22.out_canonical",)
                    if (root / "first-decode-block23-24-enabled").is_file():
                        additional += BLOCK23_24_DECODE_SITES
                        if (root / "first-decode-gdn24-operands").is_file():
                            additional += (BLOCK24_RAW_SITE,)
                            if (root / "first-decode-gdn24-qkvz-causal").is_file():
                                additional += ("gdn24.qkvz_canonical",)
                                if (root / "first-decode-tail-carry-enabled").is_file():
                                    additional += TAIL_CARRY_DECODE_SITES
                                    if (root / "first-decode-qsa31-operands").is_file():
                                        additional += BLOCK31_DECODE_SITES
                                        if (root / "first-decode-qsa31-qkv-solo-causal").is_file():
                                            additional += ("qsa31.qkv_stock_solo",)
        if (root / "first-decode-carry20-21-enabled").is_file():
            additional += BLOCK20_21_CARRY_SITES
            if (root / "first-decode-gdn20-21-operands").is_file():
                additional += BLOCK20_21_RAW_SITES
                if (root / "first-decode-gdn21-qkvz-causal").is_file():
                    additional += ("gdn21.qkvz_canonical",)
    projection = {} if capture_kind else None
    _first_decode = (index, physical_rows, frames, weights, block3, projection,
                     root if causal or phase == "head" else None, additional)
    try:
        yield
    finally:
        _first_decode = None
    if phase == "head":
        expected = {"head.input", "head.local"}
        if (root / "first-decode-head-stock-solo-causal").is_file():
            expected.add("head.effective")
    else:
        expected = {"embedding", *(f"exit.{layer:02d}" for layer in range(40))}
        if (root / "first-decode-head-enabled").is_file():
            expected.update(("final.multistream", "final.sample"))
        if block3:
            expected.update(BLOCK3_DECODE_SITES)
        if capture_kind == "hc10" and projection.get("route") == "fused":
            expected.update(site for site in additional if site not in HC10_DECODE_SITES)
        else:
            expected.update(additional)
    filename = "first-decode-head" if phase == "head" else "first-decode"
    if frames.keys() != expected:
        raise DiagnosticError(
            f"first-decode trace coverage changed: missing {sorted(expected - frames.keys())}, "
            f"extra {sorted(frames.keys() - expected)}"
        )
    rank = dist.get_rank()
    if projection is not None:
        import os

        expected_capture = {"input", "output", "weight_sha256"}
        if capture_kind == "hc10":
            expected_capture = {"route"} if projection.get("route") == "fused" else {"route", "down", "up"}
            if block15:
                expected_capture.add("qsa15")
            if qsa15_out:
                expected_capture.add("qsa15-out")
            if block17:
                expected_capture.update(("gdn17-qkvz", "gdn17-out"))
            if block16:
                expected_capture.update(("gdn16-qkvz", "gdn16-out"))
            if block19:
                expected_capture.update(("qsa19", "qsa19-out"))
            if BLOCK20_21_RAW_SITES[0] in additional:
                expected_capture.update(BLOCK20_21_PROJECTIONS)
            if BLOCK22_RAW_SITE in additional:
                expected_capture.update(BLOCK22_PROJECTIONS)
            if BLOCK24_RAW_SITE in additional:
                expected_capture.update(BLOCK23_24_PROJECTIONS)
            if BLOCK31_DECODE_SITES[0] in additional:
                expected_capture.update(BLOCK31_PROJECTIONS)
        if projection.keys() != expected_capture:
            raise DiagnosticError("first-decode projection capture is incomplete")
        fd = os.open(root / f"first-decode-{capture_kind}-rank-{rank}.pt",
                     os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as out:
            torch.save(projection, out)
    if weights is not None:
        import os

        if weights.keys() != {"sha256"}:
            raise DiagnosticError("first-decode vocabulary shard fingerprint is missing")
        fd = os.open(root / f"first-decode-operands-rank-{rank}.pt",
                     os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as out:
            torch.save(dict(hidden=frames["head.input"].unsqueeze(0).cpu(),
                            local=frames["head.local"].unsqueeze(0).cpu(),
                            weight_sha256=weights["sha256"]), out)
    write_private(root / f"{filename}-rank-{rank}.json", dict(
        history_sha256=history.sha256, rank=rank, position=rows.positions[position],
        native_rows=physical_rows, index=index,
        **({"hc10_route": projection["route"]} if capture_kind == "hc10" else {}), boundaries={
            site: dict(dtype=str(value.dtype), shape=list(value.shape),
                       sha256=hashlib.sha256(value.cpu().view(torch.uint8).numpy()).hexdigest())
            for site, value in frames.items()
        },
    ))


def observe_decode_panel(site, tensor):
    if _decode_panel is not None:
        width, indices, sites, frames, _, _ = _decode_panel
        if site in sites:
            if site in frames or tensor is None or tensor.ndim < 2 or tensor.shape[0] != width:
                raise DiagnosticError(f"Score-window boundary {site} lost physical row identity")
            frames[site] = tensor.detach()[list(indices)].contiguous()


def capture_panel_qsa7_output(inputs, weight, output):
    """Retain the first-wave rank-local operand for independent certification."""
    if _decode_panel is None:
        return
    width, indices, sites, _, state_scope, _ = _decode_panel
    if "qsa7.out_local" not in sites or state_scope is None or state_scope[2] != 49:
        return

    import hashlib
    import os

    import torch
    import torch.distributed as dist

    root = _qsa7_panel_root
    if root is None or not (root / "first-decode-panel-qsa7-operands").is_file():
        return
    if ((width, indices) not in ((4, (0, 1, 2, 3)), (8, (0, 1, 2, 3)))
            or inputs.shape != (width, 2048) or output.shape != (width, 2048)
            or weight.shape != (2048, 2048)
            or any(value.dtype != torch.bfloat16 or value.device != inputs.device
                   for value in (inputs, weight, output))):
        raise DiagnosticError("Block 7 output replay changed its frozen descriptor")
    rank = dist.get_rank()
    path = root / f"first-decode-panel-qsa7-local-position-50-rank-{rank}.pt"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        torch.save(dict(input=inputs[indices[1]].detach().cpu().contiguous(),
                        output=output[indices[1]].detach().cpu().contiguous(),
                        weight_sha256=hashlib.sha256(weight.detach().cpu().contiguous()
                                                     .view(torch.uint8).numpy()).hexdigest()), stream)


def intervene_panel_qsa7_output(inputs, weight, output):
    """Substitute only the certified position-50 coordinates before TP reduction."""
    root = _qsa7_panel_root
    if root is None or not (root / "first-decode-panel-qsa7-causal").is_file():
        return output
    width, indices, _, _, state_scope, _ = _decode_panel
    if state_scope is None or state_scope[2] != 49:
        return output

    import hashlib
    import json

    import torch
    import torch.distributed as dist

    from .diagnostic_contract import write_private

    rank = dist.get_rank()
    if ((width, indices) not in ((4, (0, 1, 2, 3)), (8, (0, 1, 2, 3)))
            or rank not in (0, 1) or inputs.shape != (width, 2048) or output.shape != (width, 2048)
            or weight.shape != (2048, 2048)
            or any(value.dtype != torch.bfloat16 or value.device != inputs.device
                   for value in (inputs, weight, output))):
        raise DiagnosticError("QSA7 substitution changed its frozen descriptor")

    def digest(value):
        return hashlib.sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()

    arm = "solo" if width == 4 else "grouped"
    index = indices[1]
    cell = json.loads((root / "qsa7-causal-certificate.json").read_text())["ranks"][str(rank)]
    raw = (root / f"qsa7-position-50-rank-{rank}.bf16").read_bytes()
    if (len(raw) != 4096 or hashlib.sha256(raw).hexdigest() != cell["reference_sha256"]
            or digest(inputs[index]) != cell["input_sha256"] or digest(weight) != cell["weight_sha256"]
            or digest(output[index]) != cell["stock_output_sha256"][arm]):
        raise DiagnosticError("QSA7 substitution failed checkpoint or frozen operand identity")
    reference = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).to(output.device)
    coordinates = (output[index].view(torch.int16) != reference.view(torch.int16)).nonzero().flatten()
    if coordinates.tolist() != cell["stock_vs_reference_indices"][arm]:
        raise DiagnosticError("QSA7 substitution escaped the certified coordinate set")
    effective = output
    if coordinates.numel():
        effective = output.clone()
        effective[index, coordinates] = reference[coordinates]
    peer_rows_exact = all(torch.equal(effective[rows].view(torch.int16), output[rows].view(torch.int16))
                          for rows in (slice(index), slice(index + 1, None)))
    if not peer_rows_exact or digest(effective[index]) != cell["reference_sha256"]:
        raise DiagnosticError("QSA7 substitution changed an unselected row or missed the exact reference")
    write_private(root / f"first-decode-panel-qsa7-causal-position-50-rank-{rank}.json", dict(
        position=50, rank=rank, rows=width, index=index, coordinates=coordinates.tolist(),
        effective_sha256=cell["reference_sha256"], peer_rows_exact=peer_rows_exact,
    ))
    return effective


def capture_panel_qsa_read(query, keys, values, logical, table, owners, stock):
    """Capture the selected FP8 cache bytes read by Block 3 at position 52."""
    root = _qsa7_panel_root
    if root is None or not (root / "first-decode-panel-qsa-cache").is_file():
        return
    width, indices, _, _, scope, _ = _decode_panel
    if scope is None or scope[2] != 49:
        return

    import os

    import torch
    import torch.distributed as dist

    request_count, slot, _, start, end = scope
    position = 52
    index = indices[position - 49]
    if ((width, request_count, slot, start, end) not in ((4, 1, 0, 0, 4), (8, 2, 0, 0, 4))
            or index != 3 or logical.ndim != 2 or logical.shape[0] != width or query.shape != stock.shape
            or query.ndim != 3 or query.shape[0] != width or query.dtype != torch.bfloat16
            or keys.ndim != 4 or keys.shape != values.shape or keys.element_size() != 1
            or keys.dtype != values.dtype or keys.shape[-1] != query.shape[-1]
            or table.ndim != 2 or owners.shape != (width,) or int(owners[index]) != slot
            or not 0 <= slot < table.shape[0]):
        raise DiagnosticError("QSA score-window cache capture lost the first-wave owner or descriptor")
    pages, page_size, heads, head_width = keys.shape
    ordered = logical[index].tolist()
    selected = [token for token in ordered if token >= 0]
    if (not 0 < len(selected) <= position + 1 or len(set(selected)) != len(selected)
            or max(selected) > position or max(selected) // page_size >= table.shape[1]
            or 2 * len(selected) * heads * head_width > 1024**2):
        raise DiagnosticError("QSA selected-cache capture exceeds its logical witness")
    selected_tensor = torch.tensor(selected, dtype=torch.long, device=keys.device)
    physical = table[slot].index_select(0, selected_tensor // page_size).long()
    if any(not 0 <= page < pages for page in physical.tolist()):
        raise DiagnosticError("QSA selected-cache capture resolved an invalid page")
    offset = selected_tensor % page_size
    rank = dist.get_rank()
    frame = dict(position=position, rank=rank, rows=width, index=index, owner=slot,
                 page_size=page_size, cache_dtype=str(keys.dtype), logical=ordered,
                 physical_pages=physical.tolist(),
                 query=query[index].detach().cpu().contiguous(), stock=stock[index].detach().cpu().contiguous(),
                 key=keys.view(torch.uint8)[physical, offset].detach().cpu().contiguous(),
                 value=values.view(torch.uint8)[physical, offset].detach().cpu().contiguous())
    path = root / f"first-decode-panel-qsa-cache-position-{position}-rank-{rank}.pt"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        torch.save(frame, stream)



def intervene_panel_gdn2_producer(inputs, weight, output, *, layer=2):
    """Correct the certified position-51 writer input, before tensor-parallel reduction."""
    root = _qsa7_panel_root
    marker, target_rank, position = {
        2: ("gdn2-producer", 1, 51), 3: ("frontier-output-3", 0, 52), 5: ("frontier-output-5", 0, 52),
        15: ("frontier-output-15", 0, 51), 17: ("frontier-output-17", 0, 50),
        "qsa15": ("qsa15-packed-causal", 1, 51),
        "qsa23-packed": ("qsa23-packed-causal", 1, 50),
        "qsa23-out": ("qsa23-out-causal", 0, 50),
        "qsa19-packed": ("qsa19-packed-next-causal", 1, 51),
        "qsa19-out": ("qsa19-out-next-causal", 0, 51),
        "gdn25-rank0": ("gdn25-packed-rank0-causal", 0, 50),
        "gdn25-rank1": ("gdn25-packed-rank1-causal", 1, 50),
        "gdn25-successor-z": ("gdn25-successor-z-causal", 1, 51),
        "qsa27-packed": ("qsa27-packed-next-causal", 1, 50),
        "qsa27-packed52-r0": ("qsa27-packed-pos52-rank0", 0, 52),
        "qsa27-packed52-r1": ("qsa27-packed-pos52-rank1", 1, 52),
        "qsa3-packed53-r1": ("qsa3-packed-pos53-rank1", 1, 53),
        "qsa3-packed54-r0": ("qsa3-packed-pos54-rank0", 0, 54),
        "qsa3-packed54-r1": ("qsa3-packed-pos54-rank1", 1, 54),
        "qsa3-packed57-r0": ("qsa3-packed-pos57-rank0", 0, 57),
        "qsa3-packed59-r1": ("qsa3-packed-pos59-rank1", 1, 59),
        "qsa31-packed-r0": ("qsa31-packed-r0-causal", 0, 50),
        "qsa31-packed-r1": ("qsa31-packed-r1-causal", 1, 50),
        "qsa31-successor-r0": ("qsa31-successor-r0-causal", 0, 51),
        "qsa31-successor-r1": ("qsa31-successor-r1-causal", 1, 51),
        "qsa39-successor-r0": ("qsa39-successor-r0-causal", 0, 51),
        "qsa39-successor-r1": ("qsa39-successor-r1-causal", 1, 51),
        "qsa27-out": ("qsa27-out-next-causal", 0, 50),
        "gdn21-packed": ("gdn21-packed-next-causal", 0, 51),
        "gdn10-out": ("gdn10-out-pos52-rank1", 1, 52),
        "gdn20-out": ("gdn20-out-pos52-rank0", 0, 52),
        "gdn21-out52-r0": ("gdn21-out-pos52-rank0", 0, 52),
        "gdn21-out52-r1": ("gdn21-out-pos52-rank1", 1, 52),
        "gdn25-out52-r1": ("gdn25-out-pos52-rank1", 1, 52),
        "gdn28-out52-r0": ("gdn28-out-pos52-rank0", 0, 52),
        "gdn28-out52-r1": ("gdn28-out-pos52-rank1", 1, 52),
        "gdn0-out58-r0": ("gdn0-out-pos58-rank0", 0, 58),
        "gdn0-out58-r1": ("gdn0-out-pos58-rank1", 1, 58),
        "gdn0-out60-r0": ("gdn0-out-pos60-rank0", 0, 60),
        "gdn0-out60-r1": ("gdn0-out-pos60-rank1", 1, 60),
        "gdn2-packed55-r0": ("gdn2-packed-pos55-rank0", 0, 55),
        "gdn2-packed55-r1": ("gdn2-packed-pos55-rank1", 1, 55),
        "gdn2-packed56-r0": ("gdn2-packed-pos56-rank0", 0, 56),
        "gdn2-packed60-r0": ("gdn2-packed-pos60-rank0", 0, 60),
        "gdn2-packed60-r1": ("gdn2-packed-pos60-rank1", 1, 60),
        "gdn2-packed62-r1": ("gdn2-packed-pos62-rank1", 1, 62),
        "gdn2-packed63-r1": ("gdn2-packed-pos63-rank1", 1, 63),
        "gdn5-packed53-r0": ("gdn5-packed-pos53-rank0", 0, 53),
        "gdn5-packed53-r1": ("gdn5-packed-pos53-rank1", 1, 53),
        "gdn4-packed55-r1": ("gdn4-packed-pos55-rank1", 1, 55),
        "gdn4-packed56-r1": ("gdn4-packed-pos56-rank1", 1, 56),
        "gdn4-packed59-r1": ("gdn4-packed-pos59-rank1", 1, 59),
        "gdn4-packed61-r0": ("gdn4-packed-pos61-rank0", 0, 61),
        "gdn1-out61-r0": ("gdn1-out-pos61-rank0", 0, 61),
        "shared21-pos52": ("shared21-gate-up-pos52-rank1", 1, 52),
        "shared1-pos58-r0": ("shared1-gate-up-pos58-rank0", 0, 58),
        "shared1-pos58-r1": ("shared1-gate-up-pos58-rank1", 1, 58),
        "shared1-pos61-r0": ("shared1-gate-up-pos61-rank0", 0, 61),
        "shared1-pos61-r1": ("shared1-gate-up-pos61-rank1", 1, 61),
        "shared3-pos53-r0": ("shared3-gate-up-pos53-rank0", 0, 53),
        "shared3-pos53-r1": ("shared3-gate-up-pos53-rank1", 1, 53),
        "shared39-pos52-r1": ("shared39-gate-up-pos52-rank1", 1, 52),
        "gdn28-out": ("gdn28-out-causal", 1, 50),
        "gdn28-successor": ("gdn28-successor-packed-causal", 1, 51),
        "gdn30-packed": ("gdn30-packed-causal", 0, 50),
        "gdn30-out": ("gdn30-out-causal", 1, 50),
        "gdn36-successor-out-r0": ("gdn36-successor-out-r0-causal", 0, 51),
        "gdn36-successor-out-r1": ("gdn36-successor-out-r1-causal", 1, 51),
        "gdn38-out-r0": ("gdn38-out-r0-causal", 0, 50),
        "gdn38-out-r1": ("gdn38-out-r1-causal", 1, 50),
        "gdn30-out-rank0": ("gdn30-out-rank0-causal", 0, 50),
        "hc19-packed-r0": ("hc19-packed-r0-causal", 0, 52),
        "hc19-packed-r1": ("hc19-packed-r1-causal", 1, 52),
        "hc35-packed-r0": ("hc35-packed-r0-causal", 0, 50),
        "hc35-packed-r1": ("hc35-packed-r1-causal", 1, 50),
        "shared5": ("shared5-gate-up-causal", 1, 52),
        "shared14": ("shared14-gate-up-causal", 1, 52),
        "shared30": ("shared30-gate-up-causal", 0, 50),
        "shared21": ("shared21-gate-up-causal", 1, 51),
        "shared36-r0": ("shared36-r0-gate-up-causal", 0, 51),
        "shared36-r1": ("shared36-r1-gate-up-causal", 1, 51),
        "shared28": ("shared28-gate-up-causal", 1, 50),
        "gdn17-out-rank0": ("gdn17-out-pos51-rank0", 0, 51),
        "gdn17-out-rank1": ("gdn17-out-pos51-rank1", 1, 51),
    }[layer]
    if root is None or not (root / f"first-decode-panel-{marker}").is_file():
        return output
    width, indices, _, _, scope, _ = _decode_panel
    wave = position - (position - 49) % 4
    if scope is None or scope[2] != wave:
        return output

    import hashlib
    import json

    import torch
    import torch.distributed as dist

    from .diagnostic_contract import write_private

    rank = dist.get_rank()
    if rank != target_rank:
        return output
    input_width = 8192 if layer in ("hc19-packed-r0", "hc19-packed-r1", "hc35-packed-r0", "hc35-packed-r1") else 2048
    output_width = {"qsa15": 4608, "qsa23-packed": 4608, "qsa19-packed": 4608, "qsa27-packed": 4608, "qsa27-packed52-r0": 4608, "qsa27-packed52-r1": 4608, "qsa3-packed53-r1": 4608, "shared5": 512, "shared14": 512, "shared28": 512, "shared30": 512, "shared21": 512, "shared21-pos52": 512, "shared36-r0": 512, "shared36-r1": 512,
                    "shared1-pos58-r0": 512, "shared1-pos58-r1": 512,
                    "shared1-pos61-r0": 512, "shared1-pos61-r1": 512,
                    "shared3-pos53-r0": 512, "shared3-pos53-r1": 512,
                    "shared39-pos52-r1": 512,
                    "qsa3-packed54-r0": 4608,
                    "qsa3-packed54-r1": 4608,
                    "qsa3-packed57-r0": 4608,
                    "qsa3-packed59-r1": 4608,
                    "gdn2-packed55-r0": 6144,
                    "gdn2-packed55-r1": 6144,
                    "gdn2-packed56-r0": 6144,
                    "gdn2-packed60-r0": 6144,
                    "gdn2-packed60-r1": 6144,
                    "gdn2-packed62-r1": 6144,
                    "gdn2-packed63-r1": 6144,
                    "gdn5-packed53-r0": 6144,
                    "gdn5-packed53-r1": 6144,
                    "gdn4-packed55-r1": 6144,
                    "gdn4-packed56-r1": 6144,
                    "gdn4-packed59-r1": 6144,
                    "gdn4-packed61-r0": 6144,
                    "gdn25-rank0": 6144, "gdn25-rank1": 6144, "gdn25-successor-z": 6144, "gdn21-packed": 6144, "gdn28-successor": 6144, "gdn30-packed": 6144,
                    "qsa31-packed-r0": 4608, "qsa31-packed-r1": 4608,
                    "qsa31-successor-r0": 4608, "qsa31-successor-r1": 4608,
                    "qsa39-successor-r0": 4608, "qsa39-successor-r1": 4608,
                    "hc19-packed-r0": 272, "hc19-packed-r1": 272,
                    "hc35-packed-r0": 272, "hc35-packed-r1": 272}.get(layer, 2048)
    scored_indices = (0, 1, 2) if wave == 61 else (0, 1, 2, 3)
    if width not in (4, 8) or (indices != scored_indices
            or inputs.shape != (width, input_width) or output.shape != (width, output_width)
            or weight.shape != (output_width, input_width)
            or any(value.dtype != torch.bfloat16 or value.device != inputs.device
                   for value in (inputs, weight, output))):
        raise DiagnosticError("Projection output intervention changed its descriptor")

    def digest(value):
        return hashlib.sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()

    arm = "solo" if width == 4 else "grouped"
    index = indices[position - wave]
    cell = json.loads((root / f"{marker}-certificate.json").read_text())
    payload = cell["arm_payloads"][arm] if layer == "gdn25-successor-z" else cell["payload"]
    raw = (root / payload["name"]).read_bytes()
    if (len(raw) != output_width * 2 or hashlib.sha256(raw).hexdigest() != payload["reference_sha256"]
            or digest(inputs[index]) != payload["input_sha256"] or digest(weight) != cell["weight_sha256"]
            or digest(output[index]) != payload["stock_sha256"][arm]):
        raise DiagnosticError("Projection output intervention failed frozen input, stock, or weight identity")
    exact = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).to(output.device)
    coords = (output[index].view(torch.int16) != exact.view(torch.int16)).nonzero().flatten()
    if coords.tolist() != cell["stock_vs_reference_indices"][arm]:
        raise DiagnosticError("Projection output intervention escaped the certified coordinate")
    effective = output
    if coords.numel():
        effective = output.clone()
        effective[index, coords] = exact[coords]
    unchanged = torch.equal(effective[:index].view(torch.int16), output[:index].view(torch.int16)) and torch.equal(
        effective[index + 1:].view(torch.int16), output[index + 1:].view(torch.int16),
    )
    if not unchanged or digest(effective[index]) != payload["reference_sha256"]:
        raise DiagnosticError("Projection output intervention modified an unselected row")
    write_private(root / f"first-decode-panel-{marker}-position-{position}-rank-{rank}.json", dict(
        position=position, rank=rank, rows=width, index=index, coordinates=coords.tolist(),
        effective_sha256=payload["reference_sha256"], unchanged_rows=True,
    ))
    return effective



def capture_panel_shared5_projection(inputs, weight, output, *, layer=5, kind="gate-up", position=None):
    """Capture a sealed rank-local shared expert projection."""
    root = _qsa7_panel_root
    default_position, marker = {
        1: (58, "first-decode-panel-shared13-later"),
        3: (53, "first-decode-panel-shared13-later"),
        5: (52, "first-decode-panel-shared5-gdn20.json"),
        14: (52, "first-decode-panel-mlp14-position52.json"),
        28: (50, "first-decode-panel-moe28-operators.json"),
        30: (50, "first-decode-panel-moe30-operators.json"),
        35: (50, "first-decode-panel-moe35-operators.json"),
        36: (51, "first-decode-panel-moe36-operators.json"),
        21: (51, "first-decode-panel-block21-successor-operators.json"),
        39: (50, "first-decode-panel-block39-operators.json"),
    }[layer]
    if position is None:
        position = default_position
    elif (layer, position) == (21, 52):
        marker = "first-decode-panel-block21-position52-outputs"
    elif (layer, position) == (39, 52):
        marker = "first-decode-panel-shared39-position52"
    elif (layer, position) == (1, 61):
        marker = "first-decode-panel-shared13-later"
    else:
        raise DiagnosticError("Unexpected shared expert projection witness")
    if root is None or not (root / marker).is_file():
        return
    width, indices, _, _, scope, _ = _decode_panel
    wave = position - (position - 49) % 4
    if scope is None or scope[2] != wave:
        return

    import hashlib
    import os

    import torch
    import torch.distributed as dist

    in_width, out_width = {"gate-up": (2048, 512), "down": (256, 2048)}[kind]
    scored_indices = (0, 1, 2) if (layer, position) == (1, 61) else (0, 1, 2, 3)
    if width not in (4, 8) or (indices != scored_indices
            or inputs.shape != (width, in_width) or output.shape != (width, out_width)
            or weight.shape != (out_width, in_width)
            or any(x.dtype != torch.bfloat16 or x.device != inputs.device for x in (inputs, weight, output))):
        raise DiagnosticError("Shared expert projection capture changed its exact descriptor")
    rank = dist.get_rank()
    index = indices[position - wave]
    frame = dict(rank=rank, position=position, rows=width, index=index,
                 input=inputs[index].detach().cpu().contiguous(), output=output[index].detach().cpu().contiguous(),
                 weight_sha256=hashlib.sha256(weight.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest())
    stem = "shared5-projection" if layer == 5 else f"shared{layer}-{kind}-projection"
    path = root / f"first-decode-panel-{stem}-position-{position}-rank-{rank}.pt"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        torch.save(frame, stream)


def capture_panel_qsa15_packed(inputs, weight, output, *, layer=15, successor=False, position=None):
    """Capture a declared QSA packed projection witness."""
    default_position, marker = {
        3: (53, "first-decode-panel-qsa3-position53"),
        15: (51, "first-decode-panel-combined-frontiers.json"),
        23: (50, "first-decode-panel-qsa23-gdn6-operands.json"),
        19: (51, "first-decode-panel-successor-operands.json"),
        27: (50, "first-decode-panel-qsa27-gdn21.json"),
        31: (50, "first-decode-panel-qsa31-operators.json"),
        35: (50, "first-decode-panel-qsa35-operators.json"),
        39: (50, "first-decode-panel-block39-operators.json"),
    }[layer]
    if successor:
        if layer not in (31, 39):
            raise DiagnosticError("Successor QSA capture is scoped to Blocks 31 and 39")
        default_position, marker = 51, f"first-decode-panel-qsa{layer}-successor.json"
    if position is None:
        position = default_position
    elif (layer, position, successor) == (27, 52, False):
        marker = "first-decode-panel-qsa27-position52"
    elif layer == 3 and position in (54, 57, 58, 59, 60) and not successor:
        marker = "first-decode-panel-qsa3-later"
    else:
        raise DiagnosticError("Unsupported explicit QSA packed capture position")
    root = _qsa7_panel_root
    if root is None or not (root / marker).is_file():
        return
    width, indices, _, _, scope, _ = _decode_panel
    wave = position - (position - 49) % 4 if layer == 3 else 49
    if scope is None or scope[2] != wave:
        return

    import hashlib
    import os

    import torch
    import torch.distributed as dist

    if ((width, indices) not in ((4, (0, 1, 2, 3)), (8, (0, 1, 2, 3)))
            or inputs.shape != (width, 2048) or output.shape != (width, 4608)
            or weight.shape != (4608, 2048)
            or any(x.dtype != torch.bfloat16 or x.device != inputs.device for x in (inputs, weight, output))):
        raise DiagnosticError("QSA packed frontier changed its descriptor")
    rank = dist.get_rank()
    index = indices[position - wave]
    frame = dict(rank=rank, position=position, rows=width, index=index,
                 input=inputs[index].detach().cpu().contiguous(), output=output[index].detach().cpu().contiguous(),
                 weight_sha256=hashlib.sha256(weight.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest())
    path = root / f"first-decode-panel-combined-qsa{layer}-position-{position}-rank-{rank}.pt"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        torch.save(frame, stream)


def capture_panel_frontier_output(layer, inputs, weight, output, *, position=None):
    """Capture the rank-local output projection at each observed failing frontier."""
    root = _qsa7_panel_root
    if root is None or not (root / "first-decode-panel-post-packed.json").is_file():
        return
    width, indices, _, _, scope, _ = _decode_panel
    wave = 49 if position is None else position - (position - 49) % 4
    if scope is None or scope[2] != wave:
        return

    import hashlib
    import os

    import torch
    import torch.distributed as dist

    if position is None:
        position = {2: 51, 3: 52, 5: 52, 15: 51, 17: 50, 18: 50}[layer]
    else:
        marker = {
            (3, 53): "first-decode-panel-qsa3-position53",
            (6, 53): "first-decode-panel-gdn6-later",
            **{(2, pos): "first-decode-panel-gdn2-later" for pos in (55, 56, 60, 62, 63)},
            (1, 58): "first-decode-panel-gdn1-later-outputs",
            (1, 61): "first-decode-panel-gdn1-later-outputs",
            (10, 52): "first-decode-panel-gdn10-recurrence.json",
            (20, 52): "first-decode-panel-gdn20-recurrence.json",
            (17, 51): "first-decode-panel-successor-outputs.json",
            (23, 50): "first-decode-panel-qsa23-gdn6-operands.json",
            (19, 51): "first-decode-panel-successor-operands.json",
            (27, 50): "first-decode-panel-qsa27-gdn21.json",
            (21, 51): "first-decode-panel-qsa27-gdn21.json",
            (21, 52): "first-decode-panel-block21-position52-outputs",
            (25, 52): "first-decode-panel-block25-position52-output",
            (28, 50): "first-decode-panel-gdn21-gdn28.json",
            (28, 52): "first-decode-panel-gdn28-position52-output",
            (32, 52): "first-decode-panel-gdn32-position52",
            (37, 52): "first-decode-panel-gdn37-position52",
            (0, 58): "first-decode-panel-gdn0-later-outputs",
            (0, 60): "first-decode-panel-gdn0-later-outputs",
            (30, 50): "first-decode-panel-gdn30-operators.json",
            (31, 50): "first-decode-panel-qsa31-operators.json",
            (31, 51): "first-decode-panel-qsa31-successor.json",
            (39, 51): "first-decode-panel-qsa39-successor.json",
            (35, 50): "first-decode-panel-qsa35-operators.json",
            (39, 50): "first-decode-panel-block39-operators.json",
            (38, 50): "first-decode-panel-block38-residual.json",
            (36, 51): "first-decode-panel-block36-successor.json",
            (36, 52): "first-decode-panel-gdn36-recurrence.json",
        }[layer, position]
        if not (root / marker).is_file():
            return
    scored_indices = (0, 1, 2) if wave == 61 else (0, 1, 2, 3)
    if width not in (4, 8) or (indices != scored_indices
            or inputs.shape != (width, 2048) or output.shape != (width, 2048)
            or weight.shape != (2048, 2048)
            or any(x.dtype != torch.bfloat16 or x.device != inputs.device for x in (inputs, weight, output))):
        raise DiagnosticError("Output frontier capture changed the sealed descriptor")
    rank = dist.get_rank()
    index = indices[position - wave]
    frame = dict(
        layer=layer, rank=rank, position=position, rows=width, index=index,
        input=inputs[index].detach().cpu().contiguous(), output=output[index].detach().cpu().contiguous(),
        weight_sha256=hashlib.sha256(weight.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest(),
    )
    path = root / f"first-decode-panel-post-packed-layer-{layer}-position-{position}-rank-{rank}.pt"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        torch.save(frame, stream)


def capture_panel_gdn_projection(layer, inputs, weight, packed):
    """Capture the rank-local packed projection before downstream replay hooks."""
    root = _qsa7_panel_root
    if root is None or not (root / "first-decode-panel-gdn-packed-operands").is_file():
        return
    width, indices, _, _, scope, _ = _decode_panel
    layers = (2, 14)
    layers += tuple(i for i in (10, 20) if i not in layers
                    and (root / f"first-decode-panel-gdn{i}-recurrence.json").is_file())
    if (root / "first-decode-panel-residual-frontiers.json").is_file():
        layers += (17,)
    if (root / "first-decode-panel-moe5-gdn18.json").is_file():
        layers += (18,)
    if (root / "first-decode-panel-shared5-gdn20.json").is_file():
        layers += (20,)
    if (root / "first-decode-panel-qsa23-gdn6-operands.json").is_file():
        layers += (6,)
    if (root / "first-decode-panel-successor-operands.json").is_file():
        layers += (25,)
    if (root / "first-decode-panel-qsa27-gdn21.json").is_file():
        layers += (21,)
    if (root / "first-decode-panel-gdn21-gdn28.json").is_file():
        layers += (28,)
    if (root / "first-decode-panel-gdn30-operators.json").is_file():
        layers += (30,)
    if (root / "first-decode-panel-gdn32-position52").is_file():
        layers += (32,)
    if (root / "first-decode-panel-gdn37-position52").is_file():
        layers += (37,)
    if (root / "first-decode-panel-block36-successor.json").is_file():
        layers += (36,)
    later = {4: (53, 57, 61), 5: (53,)}
    if (root / "first-decode-panel-gdn45-later").is_file():
        layers += tuple(later)
    name = next((i for i in layers if layer.prefix.endswith(f".layers.{i}.linear_attn")), None)
    waves = later.get(name, (49,))
    if name == 6 and (root / "first-decode-panel-gdn6-later").is_file():
        waves = (49, 53)
    if name == 2 and (root / "first-decode-panel-gdn2-later").is_file():
        waves = (49, 53, 57, 61)
    if scope is None or scope[2] not in waves or name is None:
        return
    wave = scope[2]

    import hashlib
    import os

    import torch
    import torch.distributed as dist

    scored_indices = (0, 1, 2) if wave == 61 else (0, 1, 2, 3)
    if width not in (4, 8) or (indices != scored_indices
            or inputs.shape != (width, 2048) or packed.shape != (width, 6144)
            or weight.shape != (6144, 2048)
            or any(x.dtype != torch.bfloat16 or x.device != inputs.device for x in (inputs, weight, packed))):
        raise DiagnosticError("GDN packed projection capture lost its first-wave descriptor")
    rank = dist.get_rank()
    rows = list(indices)
    frame = dict(
        layer=name, rank=rank, position=wave, rows=width,
        input=inputs[rows].detach().cpu().contiguous(), output=packed[rows].detach().cpu().contiguous(),
        weight_sha256=hashlib.sha256(weight.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest(),
    )
    path = root / f"first-decode-panel-gdn-packed-operands-layer-{name}-position-{wave}-rank-{rank}.pt"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        torch.save(frame, stream)


def intervene_panel_gdn_qkv(layer, inputs, weight, packed):
    """Apply independently rounded QKV at matched first-wave operands only."""
    root = _qsa7_panel_root
    if root is None or not (root / "first-decode-panel-gdn-packed-causal").is_file():
        return packed
    width, indices, _, _, scope, _ = _decode_panel
    layers = (2, 14, 17) if (root / "first-decode-panel-residual-causal").is_file() else (2, 14)
    if (root / "first-decode-panel-qsa15-packed-causal").is_file():
        layers += (18,)
    if (root / "first-decode-panel-gdn20-packed-causal").is_file():
        layers += (20,)
    if (root / "qsa23-gdn6-causal-baseline.json").is_file():
        layers += (6,)
    name = next((i for i in layers if layer.prefix.endswith(f".layers.{i}.linear_attn")), None)
    if scope is None or scope[2] != 49 or name is None:
        return packed

    import hashlib
    import json

    import torch
    import torch.distributed as dist

    from .diagnostic_contract import write_private

    rank = dist.get_rank()
    if ((width, indices) not in ((4, (0, 1, 2, 3)), (8, (0, 1, 2, 3)))
            or inputs.shape != (width, 2048) or packed.shape != (width, 6144)
            or weight.shape != (6144, 2048) or rank not in (0, 1)
            or any(x.dtype != torch.bfloat16 or x.device != inputs.device for x in (inputs, weight, packed))):
        raise DiagnosticError("GDN packed substitution changed its authenticated descriptor")

    def digest(tensor):
        return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()

    certificate = json.loads((root / "gdn-packed-causal-certificate.json").read_text())
    cell, = (entry for entry in certificate["results"] if (entry["layer"], entry["rank"]) == (name, rank))
    if digest(weight) != cell["weight_sha256"]:
        raise DiagnosticError("GDN packed substitution changed the pinned weight")
    arm = "solo" if width == 4 else "grouped"
    corrected = packed.clone()
    selected = set()
    receipts = []
    for row in cell["causal_rows"]:
        position = row["position"]
        index = indices[position - 49]
        control = row["arms"][arm]
        raw = (root / row["payload"]).read_bytes()
        if (len(raw) != 8192 or hashlib.sha256(raw).hexdigest() != row["reference_sha256"]
                or digest(inputs[index]) != row["input_sha256"]
                or digest(packed[index]) != control["packed_sha256"]):
            raise DiagnosticError(f"GDN packed causal operands changed at layer {name}, position {position}, rank {rank}")
        reference = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).to(packed.device)
        coords = (packed[index, :4096].view(torch.int16) != reference.view(torch.int16)).nonzero().flatten()
        if coords.tolist() != control["coordinates"]:
            raise DiagnosticError("GDN packed causal coordinates differ from the certificate")
        corrected[index, coords] = reference[coords]
        selected.add(index)
        receipts.append(dict(position=position, coordinates=coords.tolist(), qkv_sha256=digest(corrected[index, :4096])))
    unchanged = [index for index in range(width) if index not in selected]
    if (not torch.equal(corrected[unchanged].view(torch.int16), packed[unchanged].view(torch.int16))
            or not torch.equal(corrected[:, 4096:].view(torch.int16), packed[:, 4096:].view(torch.int16))
            or any(a["qkv_sha256"] != b["reference_sha256"] for a, b in zip(receipts, cell["causal_rows"], strict=True))):
        raise DiagnosticError("GDN packed replay altered unrelated rows, Z, or the certified result")
    write_private(root / f"first-decode-panel-gdn-packed-causal-layer-{name}-rank-{rank}.json", dict(
        layer=name, rank=rank, rows=width, arm=arm, unchanged_rows_and_z=True, positions=receipts,
    ))
    return corrected


def capture_panel_convolution(run, native, layer, inputs, state, weight, bias, activation, **kwargs):
    """Retain a bounded authenticated packet around the resident convolution."""
    root = _qsa7_panel_root
    if root is None or not (root / "first-decode-panel-gdn-conv-operands").is_file():
        return run(native, layer, inputs, state, weight, bias, activation, **kwargs)
    scope = _decode_panel[4]
    layers = (2, 14, 6) if (root / "first-decode-panel-successor-operands.json").is_file() else (2, 14)
    layers += tuple(i for i in (10, 20) if i not in layers
                    and (root / f"first-decode-panel-gdn{i}-recurrence.json").is_file())
    if (root / "first-decode-panel-gdn21-gdn28.json").is_file():
        layers += (21,)
    if (root / "first-decode-panel-gdn1-convolution").is_file():
        layers += (1,)
    if (root / "first-decode-panel-gdn32-recurrence.json").is_file():
        layers += (32,)
    if (root / "first-decode-panel-gdn36-recurrence.json").is_file():
        layers += (36,)
    later = {4: (53, 57, 61), 5: (53,)}
    if (root / "first-decode-panel-gdn45-later").is_file():
        layers += tuple(later)
    name = next((i for i in layers if layer.prefix.endswith(f".layers.{i}.linear_attn")), None)
    waves = (53, 57, 61) if name == 1 else later.get(name, (49,))
    if name == 2 and (root / "first-decode-panel-gdn45-later").is_file():
        waves = (49, 61)
    if scope is None or scope[2] not in waves or name is None:
        return run(native, layer, inputs, state, weight, bias, activation, **kwargs)

    import os

    import torch
    import torch.distributed as dist

    owners, slot, position, start, end = scope
    slots = kwargs["conv_state_indices"]
    counts = kwargs["num_accepted_tokens"][:owners].tolist()
    starts = kwargs["query_start_loc"][:owners + 1].tolist()
    if ((owners, slot, start, end) not in ((1, 0, 0, 4), (2, 0, 0, 4))
            or starts != list(range(0, 4 * (owners + 1), 4))
            or inputs.shape != (owners * 4, 4096) or inputs.stride() not in ((4096, 1), (6144, 1))
            or state.ndim != 3 or state.shape[1:] != (4096, 6)
            or state.stride()[1:] not in ((6, 1), (1, 4096))
            or weight.shape != (4096, 4) or bias is not None or activation != "silu"
            or kwargs["max_query_len"] != 4 or slots.numel() != owners or len(counts) != owners
            or any(not 1 <= x <= 4 for x in counts)
            or any(x.dtype != torch.bfloat16 or x.device != inputs.device for x in (inputs, state, weight))):
        raise DiagnosticError("GDN first-wave convolution packet changed its native descriptor")
    physical = slots.tolist()
    if len(set(physical)) != owners or any(not 0 < index < state.shape[0] for index in physical):
        raise DiagnosticError("GDN first-wave convolution packet has invalid state slots")

    def snapshot(value):
        return value.detach().cpu().contiguous()

    frame = dict(
        position=position, layer=name, rank=dist.get_rank(), activation=activation, focal_slot=slot,
        accepted=counts, starts=starts, physical_slots=physical, input_stride=inputs.stride(),
        state_stride=state.stride(), weight_stride=weight.stride(),
        input=snapshot(inputs), state=snapshot(state[physical]), weight=snapshot(weight),
    )
    output = run(native, layer, inputs, state, weight, bias, activation, **kwargs)
    if output.shape != inputs.shape or output.dtype != inputs.dtype:
        raise DiagnosticError("GDN first-wave convolution returned an unexpected descriptor")
    frame.update(output=snapshot(output), written_state=snapshot(state[physical]))
    path = root / f"first-decode-panel-gdn-conv-operands-layer-{name}-position-{position}-rank-{frame['rank']}.pt"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        torch.save(frame, stream)
    return output


def capture_panel_gdn6_recurrence(native, layer, **kwargs):
    """Retain a bounded native recurrent read/write packet for a selected focal wave."""
    root = _qsa7_panel_root
    if root is None:
        return native(**kwargs)
    block = next((number for number in (1, 6, 10, 20, 21, 32, 36)
                  if layer.prefix.endswith(f".layers.{number}.linear_attn")
                  and (root / f"first-decode-panel-gdn{number}-recurrence.json").is_file()), None)
    if block is None:
        return native(**kwargs)
    _, indices, _, _, scope, entries = _decode_panel
    waves = (53, 57, 61) if block == 1 else (49,)
    if scope is None or scope[2] not in waves:
        return native(**kwargs)

    import hashlib
    import os

    import torch
    import torch.distributed as dist

    owners, slot, position, start, end = scope
    indices_state = kwargs["ssm_state_indices"]
    state = kwargs["initial_state"]
    entry = entries.get(block)
    scored_indices = (0, 1, 2) if (block, position) == (1, 61) else (0, 1, 2, 3)
    if ((owners, slot, start, end) not in ((1, 0, 0, 4), (2, 0, 0, 4)) or indices != scored_indices
            or indices_state.shape != (owners, 4) or state.ndim != 4 or state.dtype != torch.float32
            or not kwargs["inplace_final_state"] or not kwargs["use_qk_l2norm_in_kernel"]
            or kwargs["cu_seqlens"].tolist() != list(range(0, 4 * (owners + 1), 4)) or entry is None):
        raise DiagnosticError(f"Block {block} recurrence capture changed its native geometry")
    index_rows = indices_state.tolist()
    counts = kwargs["num_accepted_tokens"][:owners].tolist()
    if len(counts) != owners or any(not 1 <= count <= 4 for count in counts):
        raise DiagnosticError(f"Block {block} recurrence capture changed accepted-token counts")
    physical = sorted({index for row in index_rows for index in row})
    if (len(physical) != owners * 4 or any(not 0 < index < state.shape[0] for index in physical)
            or len(physical) * state[0].numel() * state.element_size() > 8 * 1024 ** 2):
        raise DiagnosticError(f"Block {block} recurrence capture exceeded its authenticated state span")

    def snapshot(value):
        return value.detach().cpu().contiguous()

    def digest(value):
        return hashlib.sha256(value.view(torch.uint8).numpy()).hexdigest()

    read_slot = index_rows[slot][counts[slot] - 1]
    before = snapshot(state[physical])
    if read_slot != entry["recurrent_slot"] or digest(before[physical.index(read_slot)]) != entry["recurrent"]["sha256"]:
        raise DiagnosticError(f"Block {block} recurrence input differs from the sealed entry read")
    names = ("q", "k", "v", "a", "b", "A_log", "dt_bias")
    tensors = {name: snapshot(kwargs[name]) for name in names}
    strides = {name: kwargs[name].stride() for name in names}
    rank = dist.get_rank()
    history_positions = {21: [50, 51], 32: [52], 36: [52]}.get(block)
    history_operand = "q" if block == 36 else "k"
    history_suffix = "-".join(map(str, history_positions or ()))
    history_plan_file = root / f"gdn{block}-position{history_suffix}-native-{history_operand}.json"
    history_plan = None
    if history_positions and rank == 1 and history_plan_file.is_file():
        import json

        history_plan = json.loads(history_plan_file.read_bytes())
        arm = "solo" if owners == 1 else "grouped"
        row_slice = slice(history_positions[0] - position, history_positions[-1] - position + 1)
        history_cell = history_plan["arms"][arm]
        ordered = [physical.index(index) for owner in index_rows for index in owner]
        selected = list(range(4)) if owners == 1 else [0, 1, 2, 3, 4, 7]
        operand = kwargs[history_operand]
        raw = (root / history_plan["payload"]).read_bytes()
        checks = {
            "descriptor": (history_plan["layer"], history_plan["rank"], history_plan["positions"])
            == (block, 1, history_positions),
            "accepted_counts": counts == [1] * owners,
            "operand_dtype": operand.dtype == torch.bfloat16,
            "payload_size": len(raw) == len(history_positions) * operand[0, 0].numel() * operand.element_size(),
            "payload_digest": hashlib.sha256(raw).hexdigest() == history_plan["reference_sha256"],
            "initial_state": digest(before[[ordered[i] for i in selected]]) == history_cell["initial"],
            "state_inner_stride": list(state.stride()[1:]) == history_cell["state_inner_stride"],
            "beta_scale": kwargs["beta_scale"] == history_cell["beta_scale"],
        }
        expected_operands = history_cell["operands"]
        checks["operand_names"] = expected_operands.keys() == tensors.keys()
        for name, value in tensors.items():
            checks[f"operand_{name}"] = digest(value) == expected_operands.get(name)
        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            slot_hashes = history_cell.get("initial_slots")
            slot_detail = ""
            if "initial_state" in failed and slot_hashes is not None:
                if set(slot_hashes) != {str(index) for index in selected}:
                    raise DiagnosticError(f"Block {block} history replay has invalid diagnostic slot identities")
                changed_slots = [index for index in selected
                                 if digest(before[ordered[index]]) != slot_hashes[str(index)]]
                read_slots = [owner * 4 + count - 1 for owner, count in enumerate(counts)]
                slot_detail = f" (changed logical slots {changed_slots}, native read slots {read_slots})"
                if (block in (32, 36) and (arm, position) == ("grouped", 49)
                        and failed == ["initial_state"] and changed_slots == [7] and read_slots == [0, 4]
                        and (root / f"gdn{block}-capture-rejected-slot7").is_file()):
                    packet = root / f"gdn{block}-rejected-slot7.pt"
                    try:
                        fd = os.open(packet, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                    except FileExistsError:
                        pass
                    else:
                        with os.fdopen(fd, "wb") as stream:
                            torch.save(dict(
                                slot7=before[ordered[7]].clone(),
                                initial=digest(before[[ordered[i] for i in selected]]),
                                initial_slots={i: digest(before[ordered[i]]) for i in selected},
                                native_read_slots=read_slots,
                                plan_sha256=hashlib.sha256(history_plan_file.read_bytes()).hexdigest(),
                            ), stream)
            raise DiagnosticError(
                f"Block {block} {arm} history replay failed authentication: {', '.join(failed)}{slot_detail}"
            )
        reference = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape_as(tensors[history_operand][0, row_slice])
        delta = [(a.flatten().view(torch.int16) != b.flatten().view(torch.int16)).nonzero().flatten().tolist()
                 for a, b in zip(tensors[history_operand][0, row_slice], reference, strict=True)]
        if delta != ([[] for _ in history_positions] if arm == "solo" else history_plan["coordinates"]):
            raise DiagnosticError(f"Block {block} history replay escaped the certified operand coordinates")
        if arm == "grouped":
            span = 1 + sum((length - 1) * stride for length, stride in zip(operand.shape, operand.stride(), strict=True))
            if any(stride <= 0 for stride in operand.stride()) or not 0 < span * operand.element_size() <= 32 * 1024**2:
                raise DiagnosticError(f"Block {block} history operand exceeded its native allocation envelope")
            effective_operand = torch.empty_strided(operand.shape, operand.stride(), device=operand.device, dtype=operand.dtype)
            effective_operand.copy_(operand)
            effective_operand[0, row_slice].copy_(reference.to(operand.device))
            kwargs[history_operand] = effective_operand
    output, last = native(**kwargs)
    frame = dict(
        position=position, rank=rank, rows=owners * 4, indices=index_rows, counts=counts,
        slots=physical, state_stride=state.stride(), beta_scale=kwargs["beta_scale"],
        initial=before, written=snapshot(state[physical]), operands=tensors, strides=strides,
        output=snapshot(output),
    )
    path = root / f"first-decode-panel-gdn{block}-recurrence-position-{position}-rank-{rank}.pt"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        torch.save(frame, stream)
    if history_plan is not None:
        from .diagnostic_contract import write_private

        written_sha = digest(frame["written"][ordered])
        output_sha = digest(frame["output"])
        if written_sha != history_cell["written"] or output_sha != history_cell["output"]:
            raise DiagnosticError(f"Block {block} history replay changed its verified output or state writes")
        write_private(root / f"gdn{block}-position{history_suffix}-native-{history_operand}-{arm}.json", dict(
            positions=history_positions, rank=rank, rows=owners * 4, coordinates=delta,
            written_sha256=written_sha, output_sha256=output_sha,
            position51_sha256=digest(frame["output"][0, 2]), position52_sha256=digest(frame["output"][0, 3]),
        ))
        return output, last
    if block in (1, 20, 32, 36):
        return output, last
    target_position, target_rank, changed_arm = {
        6: (52, 0, "solo"),
        10: (52, 0, "solo"),
        21: (51, 1, "grouped"),
    }[block]
    marker = root / f"gdn{block}-successor-recurrent-causal.json"
    if rank == target_rank and marker.is_file():
        row_index = target_position - position
        from .diagnostic_contract import write_private
        import json

        arm = "solo" if owners == 1 else "grouped"
        plan = json.loads(marker.read_text())
        ordered = [physical.index(index) for owner in index_rows for index in owner]
        checks = dict(operands={name: digest(value) for name, value in tensors.items()},
                      initial=digest(frame["initial"][ordered]), written=digest(frame["written"][ordered]),
                      output=digest(frame["output"]))
        expected_packet = plan["packet_sha256"][arm]
        predecessor = root / "gdn6-successor-recurrent-causal.json"
        scoped = root / "gdn21-after-gdn20-pos52.json"
        if block == 21 and scoped.is_file():
            seal = json.loads(scoped.read_bytes())
            upstream = json.loads((root / "first-decode-panel-gdn20-out-pos52-rank0-position-52-rank-0.json").read_bytes())
            source = json.loads((root / "gdn20-out-pos52-rank0-certificate.json").read_bytes())
            fixed = [i for i in range(owners * 4) if i != 3]
            initial = list(range(4)) if owners == 1 else [0, 1, 2, 3, 4, 7]
            packet_scope = dict(
                operands={k: digest(v if k in ("A_log", "dt_bias") else v.reshape(owners * 4, -1)[fixed])
                          for k, v in tensors.items()},
                initial=digest(frame["initial"][[ordered[i] for i in initial]]),
                written=digest(frame["written"][[ordered[i] for i in fixed]]),
                output=digest(frame["output"][:, fixed].contiguous()),
                state_inner_stride=list(state.stride()[1:]),
                operand_strides={k: list(v) for k, v in strides.items()},
                beta_scale=kwargs["beta_scale"],
            )
            if ((seal["position"], seal["layer"], seal["rank"]) != (52, 21, 1)
                    or counts != [1] * owners or packet_scope != seal["arms"][arm]
                    or upstream != dict(position=52, rank=0, rows=owners * 4, index=3, unchanged_rows=True,
                                        coordinates=source["stock_vs_reference_indices"][arm],
                                        effective_sha256=source["payload"]["reference_sha256"])):
                raise DiagnosticError("Block 21 changed an unrelated row or lost the certified Block 20 witness")
            expected_packet = checks
        if block == 21 and not scoped.is_file() and arm == "solo" and predecessor.is_file():
            scope = json.loads(predecessor.read_bytes())
            seal = json.loads((root / "gdn21-after-gdn6-pos52.json").read_bytes())
            if (scope["position"], scope["rank"], scope["coordinate"]) != (52, 0, [813]) or (
                    seal["position"], seal["rank"], seal["predecessor_reference_sha256"]
                    ) != (52, 1, scope["reference_sha256"]):
                raise DiagnosticError("Block 21 corrected solo packet lost its Block 6 witness")
            expected_packet = seal["packet_sha256"]
        if block == 21 and arm == "grouped" and predecessor.is_file() and checks != expected_packet:
            seal = json.loads((root / "gdn21-after-gdn6-pos52.json").read_bytes())
            grouped = seal["grouped_initial"]
            if ((owners, counts) != (2, [1, 1]) or grouped["stock_sha256"] != expected_packet["initial"]
                    or grouped["positions"] != [0, 1, 2, 3, 4, 7]
                    or digest(frame["initial"][[ordered[i] for i in grouped["positions"]]]) != grouped["selected_sha256"]):
                raise DiagnosticError("Block 21 grouped replay changed a read slot or frozen state")
            after_hc19 = seal.get("grouped_after_hc19")
            if after_hc19 is not None:
                upstream = json.loads((root / "first-decode-panel-hc19-packed-r1-causal-position-52-rank-1.json").read_bytes())
                if upstream != dict(position=52, rank=1, rows=8, index=3, coordinates=[180],
                                    effective_sha256=after_hc19["projection_sha256"]["1"], unchanged_rows=True):
                    raise DiagnosticError("Block 21 lost the certified grouped Block 19 intervention")
                expected_packet = after_hc19["packet_sha256"]
            # The native call reads logical slots 0 and 4 with accepted counts [1, 1].
            # Slots 5 and 6 are overwritten and checked by the complete written-state digest.
            expected_packet = dict(expected_packet, initial=checks["initial"])
        raw = (root / plan["payload"]).read_bytes()
        if ((plan["position"], plan["rank"], plan["layer"]) != (target_position, target_rank, block)
                or checks != expected_packet or len(raw) != 4096
                or hashlib.sha256(raw).hexdigest() != plan["reference_sha256"]
                or digest(frame["output"][0, row_index]) != plan["stock_sha256"][arm]):
            raise DiagnosticError(f"Block {block} successor replay lost its authenticated native packet")
        reference = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).to(output.device)
        row = output[0, row_index].flatten()
        change = (row.view(torch.int16) != reference.view(torch.int16)).nonzero().flatten().tolist()
        if change != (plan["coordinate"] if arm == changed_arm else []):
            raise DiagnosticError(f"Block {block} successor recurrence escaped its certified coordinate")
        if change:
            stock = output
            output = output.clone()
            output[0, row_index].copy_(reference.reshape_as(output[0, row_index]))
            if (not torch.equal(output[:, :row_index].view(torch.int16), stock[:, :row_index].view(torch.int16))
                    or not torch.equal(output[:, row_index + 1:].view(torch.int16), stock[:, row_index + 1:].view(torch.int16))):
                raise DiagnosticError(f"Block {block} successor replay altered an unselected row")
        write_private(root / f"gdn{block}-successor-recurrent-{arm}.json", dict(
            position=target_position, index=row_index, rank=rank, rows=owners * 4, coordinates=change,
            output_sha256=digest(snapshot(output[0, row_index])), state_writes_sha256=checks["written"],
        ))
    return output, last


def observe_panel_gdn_state(layer, metadata, convolution, recurrent):
    """Fingerprint the existing Triton entry reads for the authenticated focal owner."""
    if _decode_panel is None or _decode_panel[4] is None:
        return
    entries = _decode_panel[5]
    selected = dict.fromkeys((0, 2, *entries))
    layer_index = next((index for index in selected
                        if layer.prefix.endswith(f".layers.{index}.linear_attn")), None)
    if layer_index is None:
        return
    import hashlib
    import torch

    _, _, _, _, scope, entries = _decode_panel
    owners, slot, _, start, end = scope
    indices = metadata.spec_state_indices_tensor
    accepted = metadata.num_accepted_tokens
    starts = metadata.spec_query_start_loc
    if (entries.get(layer_index) is not None or layer.gdn_decode_kernel != "triton"
            or metadata.num_prefills or metadata.num_decodes or metadata.num_spec_decodes != owners
            or indices is None or indices.ndim != 2 or indices.shape[0] < owners or indices.shape[1] != 4
            or accepted is None or accepted.numel() < owners or starts is None or starts.numel() < owners + 1
            or starts[slot:slot + 2].tolist() != [start, end]):
        raise DiagnosticError("Score-window GDN entry lost its sealed Triton owner and geometry")
    count = int(accepted[slot])
    if not 1 <= count <= indices.shape[1]:
        raise DiagnosticError("Score-window GDN accepted width is outside the state index range")
    offset = count - 1
    finish = offset + layer.conv1d.weight.size(-1) - 1
    conv_slot, recurrent_slot = indices[slot, [0, offset]].tolist()
    if (not 0 < conv_slot < convolution.shape[0] or not 0 < recurrent_slot < recurrent.shape[0]
            or not offset < finish <= convolution.shape[-1]):
        raise DiagnosticError("Score-window GDN entry state span is out of bounds")

    def fingerprint(value):
        if not 0 < value.numel() * value.element_size() <= 8 * 1024 * 1024:
            raise DiagnosticError("Score-window GDN operand exceeds the capture cap")
        cpu = value.detach().cpu().contiguous()
        return dict(dtype=str(cpu.dtype), shape=list(cpu.shape),
                    sha256=hashlib.sha256(cpu.view(torch.uint8).numpy()).hexdigest())

    entries[layer_index] = dict(
        accepted=count, conv_slot=conv_slot, recurrent_slot=recurrent_slot, history_window=[offset, finish],
        convolution=fingerprint(convolution[conv_slot, ..., offset:finish]),
        recurrent=fingerprint(recurrent[recurrent_slot]),
    )


def capture_panel_hc35_packed(inputs, weight, output, *, layer=35):
    root = _qsa7_panel_root
    position, marker = {
        19: (52, "first-decode-panel-attn-hc19-position52.json"),
        21: (51, "first-decode-panel-block21-successor-operators.json"),
        35: (50, "first-decode-panel-hc35-packed.json"),
        39: (50, "first-decode-panel-attn-hc39-operators.json"),
    }[layer]
    if root is None or not (root / marker).is_file():
        return
    width, indices, _, _, scope, _ = _decode_panel
    if scope is None or scope[2] != 49:
        return

    import hashlib
    import os

    import torch
    import torch.distributed as dist

    if ((width, indices) not in ((4, (0, 1, 2, 3)), (8, (0, 1, 2, 3)))
            or inputs.shape != (width, 8192) or output.shape != (width, 272)
            or weight.shape != (272, 8192)
            or any(value.dtype != torch.bfloat16 or value.device != inputs.device
                   for value in (inputs, weight, output))):
        raise DiagnosticError(f"Block {layer} packed HyperConnection descriptor changed")
    rank = dist.get_rank()
    index = indices[position - 49]
    frame = dict(rank=rank, position=position, rows=width, index=index,
                 input=inputs[index].detach().cpu().contiguous(),
                 output=output[index].detach().cpu().contiguous(),
                 weight_sha256=hashlib.sha256(weight.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest())
    path = root / f"first-decode-panel-hc{layer}-packed-position-{position}-rank-{rank}.pt"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        torch.save(frame, stream)


def capture_panel_hc0_projection(part, inputs, weight, output):
    if _hc0_panel_operands is None:
        return
    import hashlib
    import torch

    width, frames, root = _hc0_panel_operands
    if part.startswith("mlp-") and not (root / "first-decode-panel-mlp-hc0-operands").is_file():
        return
    operation = part.removeprefix("mlp-")
    in_width, out_width = {"down": (8192, 272), "up": (256, 8192)}[operation]
    if (inputs.shape != (width, in_width) or output.shape != (width, out_width)
            or weight.shape != (out_width, in_width)
            or any(t.dtype != torch.bfloat16 or t.device != inputs.device for t in (inputs, weight, output))):
        raise DiagnosticError("Block 0 HyperConnection operand descriptor changed")
    weight_hash = hashlib.sha256(weight.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()
    for index, projections in frames.values():
        if part in projections:
            raise DiagnosticError("Block 0 HyperConnection projection was captured twice")
        projections[part] = dict(input=inputs[index].detach().cpu().contiguous(),
                                 output=output[index].detach().cpu().contiguous(), weight_sha256=weight_hash)


def intervene_panel_hc0_down(inputs, weight, output, *, branch="attn"):
    if _hc0_panel_operands is None:
        return output
    width, frames, root = _hc0_panel_operands
    marker, stem, part, coordinate = {
        "attn": ("first-decode-panel-hc0-causal", "hc0", "down", 85),
        "mlp": ("first-decode-panel-mlp-hc0-causal", "mlp-hc0", "mlp-down", 54),
    }[branch]
    if 53 not in frames or not (root / marker).is_file():
        return output
    import hashlib
    import json
    import torch
    import torch.distributed as dist

    from .diagnostic_contract import write_private

    rank = dist.get_rank()
    index, projections = frames[53]
    arm = {4: "solo", 8: "grouped"}.get(width)
    if rank not in (0, 1) or arm is None or index != 0 or part not in projections:
        raise DiagnosticError("Block 0 intervention lost its captured physical row")
    certificate = json.loads((root / f"{stem}-window-causal-certificate.json").read_text())
    cell = certificate["positions"]["53"][str(rank)]["down"]

    def digest(value):
        return hashlib.sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()

    checks = {
        "scope": cell["same_input"] and cell["stock_placement_indices"] == [coordinate]
        and cell["stock_vs_reference_indices"] == {"solo": [], "grouped": [coordinate]},
        "weight": projections[part]["weight_sha256"] == certificate["weight_sha256"]["down"],
        "input": digest(inputs[index]) == cell["input_sha256"][arm],
        "stock_output": digest(output[index]) == cell["stock_sha256"][arm],
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise DiagnosticError(f"Block 0 {branch} {arm} packed intervention failed authentication: {', '.join(failed)}")
    raw = (root / f"{stem}-down-exact-position-53-rank-{rank}.bf16").read_bytes()
    if len(raw) != 544 or hashlib.sha256(raw).hexdigest() != cell["reference_sha256"][arm]:
        raise DiagnosticError("Block 0 exact packed reference failed authentication")
    reference = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).to(output.device)
    selected, = torch.nonzero(output[index].view(torch.int16) != reference.view(torch.int16), as_tuple=True)
    expected = [coordinate] if arm == "grouped" else []
    if selected.tolist() != expected:
        raise DiagnosticError("Block 0 intervention escaped its low-rank coordinate")
    effective = output
    if expected:
        effective = output.clone()
        effective[index, coordinate] = reference[coordinate]
    if (digest(effective[index]) != cell["reference_sha256"][arm]
            or not torch.equal(effective[1:].view(torch.int16), output[1:].view(torch.int16))):
        raise DiagnosticError("Block 0 intervention changed an unselected row")
    write_private(root / f"{marker}-rank-{rank}.json", dict(
        position=53, rank=rank, index=index, rows=width, coordinates=expected,
        effective_sha256=cell["reference_sha256"][arm], peer_rows_exact=True,
    ))
    return effective


def captures_panel_early_carry_ple():
    return _decode_panel is not None and EARLY_CARRY_PLE_PANEL_SITES[0] in _decode_panel[2]


def capture_panel_ple_projection(embeddings, weight, packed):
    if _ple_panel_operands is None:
        return
    import hashlib
    import torch

    rows, indices, _, capture, _ = _ple_panel_operands
    if (capture or embeddings.shape != (rows, 2048) or packed.shape != (rows, 10240)
            or weight.shape != (10240, 2048)
            or any(t.dtype != torch.bfloat16 or t.device != embeddings.device for t in (embeddings, packed, weight))):
        raise DiagnosticError("PLE score-window operand descriptor changed")
    slots = list(indices)
    capture.update(
        input=embeddings[slots].detach().cpu().contiguous(),
        output=packed[slots].detach().cpu().contiguous(),
        weight_sha256=hashlib.sha256(weight.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest(),
    )


def intervene_panel_ple_kv(packed):
    if _ple_panel_operands is None:
        return packed
    rows, indices, positions, capture, root = _ple_panel_operands
    if not (root / "first-decode-panel-ple-causal").is_file():
        return packed
    import hashlib
    import json
    import torch
    import torch.distributed as dist

    from .diagnostic_contract import write_private

    arm = {4: "solo", 8: "grouped"}.get(rows)
    rank = dist.get_rank()
    if arm is None or rank not in (0, 1) or capture.keys() != {"input", "output", "weight_sha256"}:
        raise DiagnosticError("PLE intervention lost its captured native placement")
    certificate = json.loads((root / "ple-window-causal-certificate.json").read_text())
    if not certificate["identical_focal_operands"] or certificate["weight_sha256"] != capture["weight_sha256"]:
        raise DiagnosticError("PLE intervention weight differs from the certified checkpoint")
    raw = (root / f"ple-stock-solo-rank-{rank}.raw").read_bytes()
    if len(raw) != 15 * 10240 * 2:
        raise DiagnosticError("PLE stock-solo reference has an invalid span")
    stock_solo = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(15, 10240)

    def digest(tensor):
        return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()

    touched = set()
    effective = packed
    for ordinal, (index, pos) in enumerate(zip(indices, positions, strict=True)):
        if pos == 49:
            continue
        if not 50 <= pos <= 63:
            raise DiagnosticError("PLE intervention position is outside the certified window")
        cell = certificate["ranks"][str(rank)]["positions"][str(pos)]
        reference = stock_solo[pos - 49]
        if (digest(capture["input"][ordinal]) != cell["input_sha256"]
                or digest(capture["output"][ordinal]) != cell["stock_sha256"][arm]
                or digest(reference) != cell["stock_sha256"]["solo"]):
            raise DiagnosticError("PLE intervention operand or stock-solo payload changed")
        changed = int(torch.count_nonzero(capture["output"][ordinal].view(torch.int16)
                                          != reference.view(torch.int16)))
        if changed != (sum(cell["stock_placement_difference"]) if arm == "grouped" else 0):
            raise DiagnosticError("PLE intervention stock placement discrepancy changed")
        if changed:
            if not touched:
                effective = packed.clone()
            effective[index].copy_(reference.to(packed.device))
            touched.add(index)
        if digest(effective[index]) != cell["stock_sha256"]["solo"]:
            raise DiagnosticError("PLE intervention failed to reproduce the stock solo row")
        write_private(root / f"first-decode-panel-ple-causal-position-{pos}-rank-{rank}.json", dict(
            position=pos, rank=rank, rows=rows, index=index, changed=changed,
            effective_sha256=cell["stock_sha256"]["solo"],
        ))
    untouched = [index for index in range(rows) if index not in touched]
    if not torch.equal(effective[untouched].view(torch.int16), packed[untouched].view(torch.int16)):
        raise DiagnosticError("PLE intervention changed a peer or the fitted position-49 control")
    return effective


def captures_panel_early_gdn():
    return _decode_panel is not None and EARLY_GDN_PANEL_SITES[0] in _decode_panel[2]


def observe_first_decode(site, tensor, *, allow_nonmatrix=False):
    if site in _DECODER_PANEL_SITES or site in _HEAD_PANEL_SITES:
        observe_decode_panel(site, tensor)
    if _first_decode is None:
        return
    index, total, frames, *_ = _first_decode
    if (site in frames or tensor is None or tensor.ndim < 2
            or (not allow_nonmatrix and tensor.ndim != 2) or tensor.shape[0] != total):
        raise DiagnosticError(f"first-decode boundary {site} duplicated or lost physical row identity")
    frames[site] = tensor[index].detach().contiguous().clone()


def observe_first_decode_block3(site, tensor):
    if _first_decode is not None and _first_decode[4] and site in BLOCK3_DECODE_SITES:
        observe_first_decode(site, tensor)


def captures_first_decode_block31():
    return _first_decode is not None and BLOCK31_DECODE_SITES[0] in _first_decode[7]


def observe_first_decode_gdn(site, tensor):
    if _first_decode is not None and site in _first_decode[7]:
        observe_first_decode(site, tensor, allow_nonmatrix=True)


def record_first_decode_hc10_route(route):
    if _first_decode is not None and HC10_DECODE_SITES[0] in _first_decode[7]:
        capture = _first_decode[5]
        if capture or route not in ("fused", "decomposed"):
            raise DiagnosticError("invalid or duplicate scoped HC route")
        capture["route"] = route


def capture_first_decode_qkv(inputs, weight, output, *, output_width=4608, input_width=2048, part=None):
    if _first_decode is None or _first_decode[5] is None:
        return
    import hashlib
    import torch

    index, total, _, _, _, capture, *_ = _first_decode
    if part is not None:
        if part == "qsa15":
            if BLOCK15_DECODE_SITES[0] not in _first_decode[7]:
                return
        elif part == "qsa15-out":
            if QSA15_OUT_DECODE_SITES[0] not in _first_decode[7]:
                return
        elif part in ("gdn17-qkvz", "gdn17-out"):
            if BLOCK17_DECODE_SITES[0] not in _first_decode[7]:
                return
        elif part in ("gdn16-qkvz", "gdn16-out"):
            if BLOCK16_DECODE_SITES[0] not in _first_decode[7]:
                return
        elif part in ("qsa19", "qsa19-out"):
            if BLOCK19_DECODE_SITES[0] not in _first_decode[7]:
                return
        elif part in BLOCK20_21_PROJECTIONS:
            if BLOCK20_21_RAW_SITES[0] not in _first_decode[7]:
                return
        elif part in BLOCK22_PROJECTIONS:
            if BLOCK22_RAW_SITE not in _first_decode[7]:
                return
        elif part in BLOCK23_24_PROJECTIONS:
            if BLOCK24_RAW_SITE not in _first_decode[7]:
                return
        elif part in BLOCK31_PROJECTIONS:
            if not captures_first_decode_block31():
                return
        elif HC10_DECODE_SITES[0] not in _first_decode[7] or capture.get("route") != "decomposed":
            return
        if part in capture or part not in ("down", "up", "qsa15", "qsa15-out", "gdn17-qkvz", "gdn17-out",
                                                   "gdn16-qkvz", "gdn16-out", "qsa19", "qsa19-out", *BLOCK20_21_PROJECTIONS, *BLOCK22_PROJECTIONS, *BLOCK23_24_PROJECTIONS, *BLOCK31_PROJECTIONS):
            raise DiagnosticError("invalid or duplicate scoped HC projection")
        capture[part] = {}
        capture = capture[part]
    if (capture or inputs.shape != (total, input_width) or output.shape != (total, output_width)
            or weight.shape != (output_width, input_width)
            or any(t.dtype != torch.bfloat16 or t.device != inputs.device
                   for t in (inputs, weight, output))):
        raise DiagnosticError("first-decode QKV descriptor or ownership changed")
    capture["input"] = inputs[index].detach().cpu().contiguous()
    capture["output"] = output[index].detach().cpu().contiguous()
    digest = hashlib.sha256()
    for tile in weight.detach().split(1024):
        digest.update(tile.cpu().contiguous().view(torch.uint8).numpy())
    capture["weight_sha256"] = digest.hexdigest()


def intervene_first_decode_qkv(inputs, weight, stock):
    if _first_decode is None or _first_decode[6] is None:
        return stock
    import hashlib
    import json
    import torch
    import torch.distributed as dist

    from .diagnostic_contract import write_private

    rank = dist.get_rank()
    if rank != 0:
        return stock
    index, total, _, _, _, _, root, _ = _first_decode
    placement = {4: "solo", 8: "grouped"}.get(total)
    if (placement is None or index != 0 or inputs.shape != (total, 2048)
            or stock.shape != (total, 4608) or weight.shape != (4608, 2048)
            or any(t.dtype != torch.bfloat16 or t.device != inputs.device for t in (inputs, weight, stock))):
        raise DiagnosticError("QKV intervention shape or placement differs from certificate")

    def digest(tensor):
        return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()

    receipt = json.loads((root / "qkv-causal-certificate.json").read_text())
    cell = receipt["ranks"]["0"]
    expected = {"position": 49, "input": cell["input_sha256"],
                "stock": cell["stock_sha256"][placement], "weight": cell["weight_sha256"]}
    observed = {"position": receipt["position"], "input": digest(inputs[index]),
                "stock": digest(stock[index]), "weight": digest(weight)}
    if observed != expected:
        mismatch = root / "first-decode-qkv-rejected-operands.json"
        if not mismatch.is_file():
            boundaries = {}
            if _decode_panel is not None:
                _, indices, _, frames, _, _ = _decode_panel
                if index in indices:
                    ordinal = indices.index(index)
                    boundaries = {site: digest(values[ordinal]) for site, values in frames.items()
                                  if site.startswith(("gdn.", "layer2.", "layer3.", "successor.layer3.", "carry.02"))
                                  or site in ("embedding", "exit.00", "exit.01", "exit.02")}
            write_private(mismatch, dict(rank=rank, rows=total, index=index, placement=placement,
                                         observed=observed, expected=expected, upstream_boundaries=boundaries))
        raise DiagnosticError("QKV intervention operands differ from checkpoint certificate")
    raw = (root / "qkv-causal-reference.bf16").read_bytes()
    if len(raw) != 9216 or hashlib.sha256(raw).hexdigest() != cell["reference_sha256"]:
        raise DiagnosticError("QKV intervention payload differs from checkpoint certificate")
    reference = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).to(stock.device)
    changed, = torch.nonzero(
        reference.view(torch.int16) != stock[index].view(torch.int16), as_tuple=True
    )
    if changed.numel() != 1 or not 0 <= int(changed[0]) < 4096:
        raise DiagnosticError("QKV intervention must change exactly one certified query word")
    candidate = stock.clone()
    candidate[index, changed] = reference[changed]
    if digest(candidate[index]) != cell["reference_sha256"] or not torch.equal(
        candidate[1:].view(torch.int16), stock[1:].view(torch.int16)
    ):
        raise DiagnosticError("QKV intervention changed rows outside its certificate")
    write_private(root / f"qkv-causal-{placement}.json", dict(
        position=49, rank=rank, rows=total, index=index, changed_query_index=int(changed[0]),
        effective_sha256=cell["reference_sha256"], peer_rows_exact=True,
    ))
    return candidate


def intervene_first_decode_gdn4(inputs, weight, stock):
    if _first_decode is None or not _first_decode[7]:
        return stock
    import hashlib
    import json
    import torch
    import torch.distributed as dist

    from .diagnostic_contract import write_private

    index, total, _, _, _, _, root, _ = _first_decode
    if not (root / "first-decode-qkvz-causal").is_file():
        return stock
    rank = dist.get_rank()
    placement = {4: "solo", 8: "grouped"}.get(total)
    if (placement is None or index != 0 or inputs.shape != (total, 2048)
            or stock.shape != (total, 6144) or weight.shape != (6144, 2048)
            or any(t.dtype != torch.bfloat16 or t.device != inputs.device for t in (inputs, weight, stock))):
        raise DiagnosticError("GDN QKVZ intervention lost the sealed geometry")

    def digest(tensor):
        return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()

    certificate = json.loads((root / "qkvz-causal-certificate.json").read_text())
    cell = certificate["ranks"][str(rank)]
    if (certificate["position"] != 49 or digest(inputs[index]) != cell["input_sha256"]
            or digest(stock[index]) != cell["stock_sha256"][placement]
            or digest(weight) != cell["weight_sha256"]):
        raise DiagnosticError("GDN QKVZ intervention operands differ from its certificate")
    raw = (root / f"qkvz-rank-{rank}.bf16").read_bytes()
    if len(raw) != 12288 or hashlib.sha256(raw).hexdigest() != cell["reference_sha256"]:
        raise DiagnosticError("GDN QKVZ intervention reference failed authentication")
    reference = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).to(stock.device)
    plan = cell["reference_changed_indices"]
    solo, grouped = set(plan["solo"]), set(plan["grouped"])
    geometry_drift = sorted(solo ^ grouped)
    if (cell["stock_solo_to_grouped"] != 2 or len(geometry_drift) != 2
            or not 2048 <= geometry_drift[0] < 4096 <= geometry_drift[1] < 6144):
        raise DiagnosticError("GDN QKVZ intervention requires the witnessed V and Z differences")
    raw_changed, = torch.nonzero(stock[index].view(torch.int16) != reference.view(torch.int16), as_tuple=True)
    if raw_changed.tolist() != plan[placement]:
        raise DiagnosticError("GDN QKVZ intervention changed its certified discrepancy")
    selected = sorted(set(geometry_drift) & set(plan[placement]))
    candidate = stock.clone()
    indices = torch.tensor(selected, dtype=torch.long, device=stock.device)
    candidate[index, indices] = reference[indices]
    residual, = torch.nonzero(candidate[index].view(torch.int16) != reference.view(torch.int16), as_tuple=True)
    if residual.tolist() != sorted(solo & grouped) or not torch.equal(
        candidate[1:].view(torch.int16), stock[1:].view(torch.int16)
    ):
        raise DiagnosticError("GDN QKVZ intervention changed a shared or peer value")
    write_private(root / f"qkvz-causal-{placement}-rank-{rank}.json", dict(
        position=49, rank=rank, rows=total, index=index, applied=selected, retained=residual.tolist(),
        effective_sha256=digest(candidate[index]), peer_rows_exact=True,
    ))
    return candidate


def intervene_first_decode_hc10(inputs, weight, stock):
    if _first_decode is None or "layer10.hc_mix.down_effective" not in _first_decode[7]:
        return stock
    import hashlib
    import json
    import torch
    import torch.distributed as dist

    from .diagnostic_contract import write_private

    index, total, _, _, _, _, root, _ = _first_decode
    rank = dist.get_rank()
    placement = {4: "solo", 8: "grouped"}.get(total)
    if (placement is None or index != 0 or inputs.shape != (total, 8192)
            or stock.shape != (total, 272) or weight.shape != (272, 8192)
            or any(t.dtype != torch.bfloat16 or t.device != inputs.device for t in (inputs, weight, stock))):
        raise DiagnosticError("HC10 intervention lost the sealed packed geometry")

    def digest(tensor):
        return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()

    down = json.loads((root / "hc10-causal-certificate.json").read_text())["projections"]["down"]
    cell = down["ranks"][str(rank)]
    expected_indices = [] if placement == "solo" else [255]
    if (cell["stock_vs_reference_indices"][placement] != expected_indices
            or digest(inputs[index]) != cell["input_sha256"]
            or digest(stock[index]) != cell["stock_sha256"][placement]
            or digest(weight) != down["weight_sha256"]):
        raise DiagnosticError("HC10 intervention operand differs from its certificate")
    raw = (root / "hc10-down.bf16").read_bytes()
    if len(raw) != 544 or hashlib.sha256(raw).hexdigest() != cell["reference_sha256"]:
        raise DiagnosticError("HC10 intervention reference failed authentication")
    canonical = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).to(stock.device)
    changed, = torch.nonzero(stock[index].view(torch.int16) != canonical.view(torch.int16), as_tuple=True)
    if changed.tolist() != expected_indices:
        raise DiagnosticError("HC10 intervention escaped the certified low-rank coordinate")
    effective = stock if not expected_indices else stock.clone()
    if expected_indices:
        effective[index, 255] = canonical[255]
    if (digest(effective[index]) != cell["reference_sha256"]
            or not torch.equal(effective[1:].view(torch.int16), stock[1:].view(torch.int16))
            or not torch.equal(effective[index, 256:].view(torch.int16), stock[index, 256:].view(torch.int16))):
        raise DiagnosticError("HC10 intervention changed a peer, injection or padding")
    write_private(root / f"hc10-causal-{placement}-rank-{rank}.json", dict(
        position=49, rank=rank, rows=total, index=index, applied=expected_indices,
        effective_sha256=cell["reference_sha256"], injection_and_peers_exact=True,
    ))
    return effective


def intervene_first_decode_output(inputs, weight, stock, *, layer=15, block22_output=False):
    site, projection, width = {
        15: ("qsa15.out_effective", "qsa15-out", 2048),
        16: ("gdn16.out_canonical", "gdn16-out", 2048),
        19: ("qsa19.out_effective", "qsa19-out", 2048),
        21: ("gdn21.qkvz_canonical", "gdn21-qkvz", 6144),
        22: ("gdn22.qkvz_stock_solo", "gdn22-qkvz", 6144),
        24: ("gdn24.qkvz_canonical", "gdn24-qkvz", 6144),
        31: ("qsa31.qkv_stock_solo", "qsa31", 4608),
        (22, "out"): ("gdn22.out_canonical", "gdn22-out", 2048),
    }[(22, "out") if block22_output else layer]
    if _first_decode is None or site not in _first_decode[7]:
        return stock
    import hashlib
    import json
    import torch
    import torch.distributed as dist

    from .diagnostic_contract import write_private

    index, total, _, _, _, _, root, _ = _first_decode
    rank = dist.get_rank()
    placement = {4: "solo", 8: "grouped"}.get(total)
    if (placement is None or rank not in (0, 1) or index != 0
            or inputs.shape != (total, 2048) or stock.shape != (total, width)
            or weight.shape != (width, 2048)
            or any(t.dtype != torch.bfloat16 or t.device != inputs.device for t in (inputs, weight, stock))):
        raise DiagnosticError("Output projection intervention lost its sealed geometry")

    def digest(tensor):
        return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()

    certificate = json.loads((root / f"{projection}-causal-certificate.json").read_text())
    cell = certificate["ranks"][str(rank)]
    plan = cell["stock_vs_reference_indices"]
    if layer == 15:
        expected_stock = {"solo": [], "grouped": [166, 622] if rank == 0 else [88]}
    elif layer == 16:
        expected_stock = {"solo": [1687], "grouped": [762, 1291, 1687]} if rank == 0 else {
            "solo": [], "grouped": [],
        }
    elif layer == 19:
        expected_stock = {"solo": [469], "grouped": [469, 793]} if rank == 1 else {
            "solo": [], "grouped": [],
        }
    elif layer == 21:
        expected_stock = {"solo": [1226], "grouped": [18, 1048, 1226, 2252, 3617, 5952]} if rank == 0 else {
            "solo": [], "grouped": [],
        }
    elif layer == 24:
        expected_stock = {"solo": [], "grouped": [5456] if rank == 0 else []}
    elif layer == 31:
        expected_stock = {"solo": [] if rank == 0 else [1627], "grouped": [3666] if rank == 0 else []}
    elif block22_output:
        expected_stock = {"solo": [], "grouped": [[1263, 1758], [466]][rank]}
    else:
        expected_stock = {"solo": [4077], "grouped": [677, 926]} if rank == 0 else {
            "solo": [], "grouped": [3246],
        }
    if (certificate["position"] != 49 or plan != expected_stock
            or digest(inputs[index]) != cell["input_sha256"]
            or digest(stock[index]) != cell["stock_output_sha256"][placement]
            or digest(weight) != cell["weight_sha256"]):
        raise DiagnosticError(
            f"{projection} position 49 {placement} rank {rank} differs from the frozen certificate "
            f"(input={digest(inputs[index]) == cell['input_sha256']}, "
            f"output={digest(stock[index]) == cell['stock_output_sha256'][placement]}, "
            f"weight={digest(weight) == cell['weight_sha256']})"
        )
    shared = sorted(set(plan["solo"]) & set(plan["grouped"]))
    selected = sorted(set(plan[placement]) - set(shared))
    effective = stock
    if layer == 31 or (layer == 22 and not block22_output):
        raw = (root / f"{projection}-stock-solo-rank-{rank}.bf16").read_bytes()
        if len(raw) != width * 2 or hashlib.sha256(raw).hexdigest() != cell["stock_output_sha256"]["solo"]:
            raise DiagnosticError("Stock solo payload failed authentication")
        frozen_solo = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).to(stock.device)
        changed, = torch.nonzero(stock[index].view(torch.int16) != frozen_solo.view(torch.int16), as_tuple=True)
        selected = sorted(set(plan["solo"]) ^ set(plan["grouped"])) if placement == "grouped" else []
        if changed.tolist() != selected or cell["stock_different_words"] != len(set(plan["solo"]) ^ set(plan["grouped"])):
            raise DiagnosticError("Stock solo discrepancy changed")
        if selected:
            effective = stock.clone()
            effective[index, selected] = frozen_solo[selected]
        if digest(effective[index]) != cell["stock_output_sha256"]["solo"]:
            raise DiagnosticError("Projection did not reproduce stock solo")
    elif cell["stock_different_words"]:
        raw = (root / f"{projection}-rank-{rank}.bf16").read_bytes()
        if len(raw) != width * 2 or hashlib.sha256(raw).hexdigest() != cell["reference_sha256"]:
            raise DiagnosticError("Output projection reference failed authentication")
        canonical = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).to(stock.device)
        changed, = torch.nonzero(stock[index].view(torch.int16) != canonical.view(torch.int16), as_tuple=True)
        if changed.tolist() != plan[placement]:
            raise DiagnosticError("Output projection intervention escaped the certified indices")
        if selected:
            effective = stock.clone()
            effective[index, selected] = canonical[selected]
        retained, = torch.nonzero(effective[index].view(torch.int16) != canonical.view(torch.int16), as_tuple=True)
        if retained.tolist() != shared:
            raise DiagnosticError("Output projection intervention altered a shared stock discrepancy")
    elif plan[placement] or digest(stock[index]) != cell["reference_sha256"]:
        raise DiagnosticError("Unmodified output shard failed the independent reference")
    if not torch.equal(effective[1:].view(torch.int16), stock[1:].view(torch.int16)):
        raise DiagnosticError("Output projection intervention changed a peer or unselected row")

    receipt = dict(position=49, rank=rank, rows=total, index=index, applied=selected,
                   effective_sha256=digest(effective[index]), peer_rows_exact=True)
    if layer in (16, 19, 21):
        receipt["retained"] = shared
    write_private(root / f"{projection}-causal-{placement}-rank-{rank}.json", receipt)
    if layer in (19, 21, 22, 24, 31):
        observe_first_decode(site, effective)
    return effective


def intervene_successor_head(weight, hidden, logits):
    if _successor_head_panel is None:
        return logits
    import hashlib
    import json

    import torch
    import torch.distributed as dist

    from .diagnostic_contract import write_private

    root, rows, corrections = _successor_head_panel
    rank = dist.get_rank()
    if (rank not in (0, 1) or weight.shape != (124160, 2048)
            or hidden.shape != (rows, 2048) or logits.shape != (rows, 124160)
            or any(value.dtype != torch.bfloat16 or value.device != logits.device
                   for value in (weight, hidden)) or logits.dtype != torch.bfloat16):
        raise DiagnosticError("Successor vocabulary replay changed its descriptor")

    def digest(tensor):
        return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()

    effective = logits.clone()
    for position, index, name in corrections:
        receipt = json.loads((root / f"{name}.json").read_text())
        cell = receipt["ranks"][str(rank)]
        arm = "solo" if rows in (1, 4) else "mixed"
        raw = (root / f"canonical-head{position}-rank-{rank}.raw").read_bytes()
        if (receipt["position"] != position or not receipt["rank_assembly_matches_raw_logits"]
                or len(raw) != 248320 or hashlib.sha256(raw).hexdigest() != cell["reference_sha256"]
                or digest(weight) != cell["weight_sha256"] or digest(hidden[index]) != cell["input_sha256"]
                or digest(logits[index]) != cell[arm]["stock_sha256"]):
            raise DiagnosticError("Successor vocabulary replay failed stock, checkpoint or reference identity")
        reference = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).to(logits.device)
        changed = int(torch.count_nonzero(logits[index].view(torch.int16) != reference.view(torch.int16)))
        if changed != cell[arm]["differences_vs_reference"]:
            raise DiagnosticError("Successor vocabulary discrepancy changed")
        effective[index].copy_(reference)
        if digest(effective[index]) != cell["reference_sha256"]:
            raise DiagnosticError("Successor vocabulary replay altered an unselected row")
        write_private(root / f"{name}-{arm}-rank-{rank}.json", dict(
            position=position, rank=rank, rows=rows, index=index, changed=changed,
            effective_sha256=cell["reference_sha256"], peer_rows_exact=True,
        ))
    selected = {index for _, index, _ in corrections}
    peers = [index for index in range(rows) if index not in selected]
    if not torch.equal(effective[peers].view(torch.int16), logits[peers].view(torch.int16)):
        raise DiagnosticError("Successor vocabulary replay altered an unselected row")
    return effective


def intervene_first_decode_vocabulary(hidden, logits):
    if _first_decode is None:
        return logits
    index, rows, _, weights, _, _, root, _ = _first_decode
    if weights is None:
        return logits
    from .diagnostic_contract import write_private
    import hashlib
    import json
    import torch
    import torch.distributed as dist

    if root is None or not (root / "first-decode-head-stock-solo-causal").is_file():
        return logits
    rank = dist.get_rank()
    placement = {4: "solo", 8: "grouped"}.get(rows)
    if (rank not in (0, 1) or placement is None or index != 0 or hidden.shape != (rows, 2048)
            or logits.shape != (rows, 124160) or hidden.dtype != torch.bfloat16 or logits.dtype != torch.bfloat16):
        raise DiagnosticError("Vocabulary replay lost its sealed rank and row geometry")

    def digest(tensor):
        return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()

    certificate = json.loads((root / "head-stock-solo-certificate.json").read_text())
    cell = certificate["ranks"][str(rank)]
    stock = cell["solo" if placement == "solo" else "mixed"]
    restored_sha = cell["solo"]["stock_sha256"]
    if (certificate["position"] != 49 or not certificate["rank_assembly_matches_raw_logits"]
            or weights["sha256"] != cell["weight_sha256"] or digest(hidden[index]) != cell["input_sha256"]
            or digest(logits[index]) != stock["stock_sha256"]):
        raise DiagnosticError("Vocabulary replay operands differ from checkpoint evidence")
    raw = (root / f"stock-solo-rank-{rank}.raw").read_bytes()
    if len(raw) != 248320 or hashlib.sha256(raw).hexdigest() != restored_sha:
        raise DiagnosticError("Vocabulary stock-solo payload failed authentication")
    reference = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).to(logits.device)
    changed = int(torch.count_nonzero(logits[index].view(torch.int16) != reference.view(torch.int16)))
    if changed != (cell["stock_words_different"] if placement == "grouped" else 0):
        raise DiagnosticError("Vocabulary placement discrepancy changed")
    effective = logits
    if changed:
        effective = logits.clone()
        effective[index].copy_(reference)
    if digest(effective[index]) != restored_sha or not torch.equal(
            effective[1:].view(torch.int16), logits[1:].view(torch.int16)):
        raise DiagnosticError("Vocabulary replay altered a peer or failed to restore the focal row")
    observe_first_decode("head.effective", effective)
    write_private(root / f"head-stock-solo-{placement}-rank-{rank}.json", dict(
        position=49, rank=rank, rows=rows, index=index, changed=changed,
        effective_sha256=restored_sha, peer_rows_exact=True,
    ))
    return effective


def authenticate_first_decode_head_weight(weight):
    if _first_decode is None or _first_decode[3] is None:
        return
    import hashlib
    import torch

    weights = _first_decode[3]
    if weights or weight.shape != (124160, 2048) or weight.dtype != torch.bfloat16:
        raise DiagnosticError("unexpected loaded vocabulary shard")
    digest = hashlib.sha256()
    for start in range(0, weight.shape[0], 4096):
        tile = weight[start:start + 4096].detach().cpu().contiguous()
        digest.update(tile.view(torch.uint8).numpy())
    weights["sha256"] = digest.hexdigest()
