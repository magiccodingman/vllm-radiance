"""Worker-side device ownership for the guarded stock-order projection trial."""

import json
import os
from pathlib import Path

from qwen_r9700_lab.projection_ownership import ProjectionMask, projection_bounds, projection_owner

ROOT = Path("/width-layer-captures")
MARKER = ROOT / "ie024-graph-scope.json"
FIXED_NORM_TRIAL = os.getenv("RADIANCE_GRAPH_FIXED_GDN_NORM") == "1"
GRAPH_TRIAL = os.getenv("RADIANCE_GRAPH_PROJECTION_TRIAL") == "1"
GDN_VERIFIER_TRIAL = os.getenv("RADIANCE_GDN_VERIFIER_GRAPH_TRIAL") == "1"
MAX_DIAGNOSTIC_ROWS = 16


class GraphProjectionRuntime:
    def __init__(self, max_rows, device):
        self.mask = ProjectionMask(max_rows, device)
        self.plan = None
        self.audit = os.getenv("RADIANCE_GRAPH_PROJECTION_AUDIT") == "1"
        self.norm_sites = {}
        self.norm_seen = None
        self.gdn_verifier_seen = None
        self.gdn_verifier_sites = ()

    def bind(self, model):
        import torch

        modules = tuple(model.modules())
        if GDN_VERIFIER_TRIAL:
            self.bind_gdn_verifier(modules)
        norm_modules = [
            module for module in modules
            if FIXED_NORM_TRIAL and (getattr(module, "prefix", "") or "").endswith(".linear_attn")
            and hasattr(module, "norm")
        ]
        if self.audit and norm_modules:
            self.norm_seen = torch.zeros(
                (len(norm_modules), MAX_DIAGNOSTIC_ROWS), dtype=torch.bool, device=self.mask.active.device
            )
            for index, module in enumerate(norm_modules):
                self.norm_sites[index] = module.prefix
                module.radiance_norm_seen = self.norm_seen[index]
        for module in modules:
            prefix = getattr(module, "prefix", "") or ""
            if FIXED_NORM_TRIAL and prefix.endswith(".linear_attn") and hasattr(module, "norm"):
                module.radiance_projection_mask = self.mask.active
            if (hasattr(module, "input_mix_weight_down_block_inject")
                    or prefix.endswith(("linear_attn.out_proj", "shared_expert.gate_up_proj"))):
                module.radiance_projection_mask = self.mask.active

    def bind_gdn_verifier(self, modules):
        import torch
        from gdn_family_probe import digest, site_id

        rank = torch.distributed.get_rank()
        path = Path(__file__).with_name("gdn-verifier-graph-trial.json")
        expected = json.loads(path.read_text())[str(rank)]
        if not 1 <= len(expected) <= 8:
            raise ValueError("invalid GDN verifier trial size")
        selected = {}
        for module in modules:
            identifier = site_id(getattr(module, "prefix", "") or "")
            if identifier is None or str(identifier) not in expected:
                continue
            if identifier in selected or digest(module.weight) != expected[str(identifier)]:
                raise ValueError("GDN verifier trial weight or site differs from sealed evidence")
            selected[identifier] = module
        if {str(identifier) for identifier in selected} != set(expected):
            raise ValueError("missing sealed GDN verifier trial sites")
        self.gdn_verifier_sites = tuple(sorted(selected))
        self.gdn_verifier_seen = torch.zeros(len(selected), dtype=torch.bool, device=self.mask.active.device)
        for index, identifier in enumerate(self.gdn_verifier_sites):
            selected[identifier].radiance_gdn_verifier_seen = self.gdn_verifier_seen[index:index + 1]

    def refresh(self, batch, graph_mode):
        import torch

        if self.norm_seen is not None:
            self.norm_seen.zero_()
        if self.gdn_verifier_seen is not None:
            self.gdn_verifier_seen.zero_()
        if self.plan is None and MARKER.is_file():
            plan = json.loads(MARKER.read_text())
            if not isinstance(plan, dict) or not 1 <= len(plan) <= 16:
                raise ValueError("invalid fixed graph projection plan")
            self.plan = plan
        if not self.plan or batch.num_tokens_after_padding > MAX_DIAGNOSTIC_ROWS:
            self.mask.active.zero_()
            return
        slots = projection_bounds(batch.req_ids, self.plan,
                                  padded_requests=batch.query_start_loc.numel() - 1)
        device_bounds = torch.tensor(slots, dtype=torch.int32, device=batch.positions.device)
        self.mask.refresh(batch.positions, batch.query_start_loc, device_bounds)
        if self.audit and any(start >= 0 for start, _ in slots):
            self.record(batch, slots, graph_mode)

    def record_norm_dispatch(self, batch, graph_mode):
        import torch

        if self.gdn_verifier_seen is not None and self.plan and graph_mode.name == "FULL":
            size = batch.num_tokens_after_padding
            if size in (4, 8) and bool(self.mask.active[:size].all()):
                sites = [site for site, seen in zip(self.gdn_verifier_sites,
                                                   self.gdn_verifier_seen.tolist(), strict=True) if seen]
                rank = torch.distributed.get_rank()
                with (ROOT / f"gdn-verifier-graph-trial-rank{rank}.jsonl").open("a") as stream:
                    print(json.dumps(dict(batch=size, graph_mode=graph_mode.name, sites=sites)), file=stream)
        if self.norm_seen is None or not self.plan or batch.num_tokens_after_padding > MAX_DIAGNOSTIC_ROWS:
            return
        size = batch.num_tokens_after_padding
        expected = self.mask.active[:size].tolist()
        if not any(expected):
            return
        selected = [index for index, value in enumerate(expected) if value]
        seen = self.norm_seen[:, :size].tolist()
        sites = {self.norm_sites[site]: [index for index, value in enumerate(values) if value]
                 for site, values in enumerate(seen) if any(values)}
        rank = torch.distributed.get_rank()
        with (ROOT / f"ie024-graph-norm-rank{rank}.jsonl").open("a") as stream:
            print(json.dumps(dict(batch=size, graph_mode=graph_mode.name,
                                  selected=selected, sites=sites)), file=stream)


    def record(self, batch, slots, graph_mode):
        import torch

        rank = torch.distributed.get_rank()
        positions = batch.positions.tolist()
        offsets = batch.query_start_loc.tolist()
        rows = []
        for index, native in enumerate(batch.req_ids):
            start, end = slots[index]
            if start < 0:
                continue
            owner = projection_owner(native, self.plan)
            rows.extend((owner, row, positions[row], start, end)
                        for row in range(offsets[index], offsets[index + 1]))
        selected = int(self.mask.active.sum().item())
        with (ROOT / f"ie023-natural-rank{rank}.jsonl").open("a") as stream:
            record = dict(batch=len(positions), selected=selected, rows=rows,
                          graph_mode=graph_mode.name)
            print(json.dumps(record), file=stream)


def graph_mask(module, rows):
    mask = getattr(module, "radiance_projection_mask", None)
    if mask is None or rows.shape[0] > MAX_DIAGNOSTIC_ROWS:
        return None
    return mask[:rows.shape[0], None]


def choose(mask, stock, canonical):
    import torch

    return torch.where(mask, canonical, stock)



def try_gdn_verifier_graph(module, rows, bias):
    seen = getattr(module, "radiance_gdn_verifier_seen", None)
    if seen is None or rows.ndim != 2 or len(rows) not in (4, 8):
        return None
    from vllm.forward_context import get_forward_context
    from gdn_family_probe import family_descriptor, supported
    from wmma_project import project

    if get_forward_context().cudagraph_runtime_mode.name != "FULL":
        return None
    if not supported(family_descriptor(module, rows, bias)):
        raise ValueError("sealed GDN graph projection descriptor changed")
    output = project(rows, module.weight)
    seen.fill_(True)
    return output
