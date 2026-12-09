"""Expose the layer-four attention HC stages without changing witness flags."""
from pathlib import Path
import sys

from install_expanded_window import patch


def install(root, *, candidate=False, shared_family=False, hc_family=False):
    patch(root / "hyperconnection.py", (
        ('        self._radiance_trace_layer_one = ',
         '''        self.ie024_layer4_attn = ".layers.4.attn_hyper_connection" in prefix
        self._radiance_trace_layer_one = '''),
        ("    def _radiance_trace_hc(self, stage, value):\n",
         '''    def _radiance_trace_hc(self, stage, value):
        if self.ie024_layer4_attn:
            from focal_gdn import coordinate, observe
            from vllm.forward_context import get_forward_context

            coord = coordinate()
            if coord is not None and coord[0] in ("held-target", "held-width3"):
                row = coord[2]
                observe(coord, "layer4-attn-hc-" + stage, value[row],
                        position=get_forward_context().ie023_position,
                        verifier_offset=0)
'''),
    ))
    patch(root / "model.py", (
        ("        attn_hc = self.attn_hyper_connection\n        if self.layer_idx in (1, 2, 35):",
         "        attn_hc = self.attn_hyper_connection\n        if self.layer_idx in (1, 2, 4, 35):"),
        ('        if self.layer_idx in (1, 2, 35):\n            _phase2_width_layer_capture(self, "pre-attention-mix"',
         '        if self.layer_idx in (1, 2, 4, 35):\n            _phase2_width_layer_capture(self, "pre-attention-mix"'),
    ))

    if hc_family:
        patch(root / "hyperconnection.py", (
            ('        self.ie024_layer4_attn = ',
             r'''        import re
        self.ie024_hc_site = re.search(r"\.layers\.(\d+)\.(attn|mlp)_hyper_connection$", prefix)
        self.ie024_layer4_attn = '''),
        ))

    if candidate:
        patch(root / "experimental_hc.py", (
            ("    if not routing_token() or len(x) == 1:",
             '''    from focal_gdn import coordinate
    coord = coordinate()
    candidate = bool(getattr(module, "ie024_layer4_attn", False)
                     and coord is not None and coord[0] == "held-width3")
    if (not candidate and not routing_token()) or len(x) == 1:'''),
            ("    from projection import project\n", '''    from projection import project

    if candidate:
        row = coord[2]
        if len(x) != 8 or not 0 <= row < len(x):
            raise ValueError("layer-four HC candidate saw unexpected verifier geometry")
        output = lowrank.clone()
        output[row].copy_(project(x[row:row + 1], w[:256])[0])
        return output
'''),
        ))

    if hc_family:
        patch(root / "experimental_hc.py", (
            ('getattr(module, "ie024_layer4_attn", False)',
             'getattr(module, "ie024_hc_site", None) is not None'),
            ('        output[row].copy_(project(x[row:row + 1], w[:256])[0])',
             '''        output[row].copy_(project(x[row:row + 1], w[:256])[0])
        rank = torch.distributed.get_rank()
        site, role = module.ie024_hc_site.groups()
        with (ROOT / f"ie024-held-hc-rank{rank}.jsonl").open("a") as stream:
            print(json.dumps(dict(site=int(site), role=role, rows=len(x), focal_row=row)), file=stream)'''),
        ))

    if shared_family:
        patch(root / "shared_gate_family.py", (
            ('    def one(rows):',
             '''    if coord[0] == "held-width3":
        manifest = json.loads((ROOT / "ie022-shared-qualified.json").read_text())
        qualified = manifest.get(str(site), {}).get(str(rank))
        if qualified is None:
            return layer(x)
        if (not supported or qualified["descriptor"] != descriptor or
                len(x) != 8 or not 0 <= row < len(x)):
            raise ValueError("held-out shared operator saw unsupported verifier geometry")
        output, bias = layer(x)
        output[row].copy_(project_shared_gate(x[row:row + 1], layer.weight)[0])
        with (ROOT / f"ie024-held-shared-rank{rank}.jsonl").open("a") as stream:
            print(json.dumps(dict(site=site, rows=len(x), focal_row=row)), file=stream)
        return output, bias

    def one(rows):'''),
        ))


if __name__ == "__main__":
    options = sys.argv[2:]
    install(Path(sys.argv[1]), candidate="--candidate" in options,
            shared_family="--shared-family" in options, hc_family="--hc-family" in options)
