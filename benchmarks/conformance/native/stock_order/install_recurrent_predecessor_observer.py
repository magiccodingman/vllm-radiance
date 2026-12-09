"""Add the Layer 2 post-recurrence tap to the guarded eager diagnostic copy."""
import argparse
import re
from pathlib import Path


ANCHOR = """        if z_out is None:
            num_actual_tokens = attn_metadata.num_actual_tokens
            self._rms_norm_gated_cuda(
"""
OBSERVER = """        if ".layers.2." in self.prefix:
            from spec_state_boundary import capture_recurrent_predecessor
            capture_recurrent_predecessor(self, attn_metadata)
"""


COMPONENT = "    def _radiance_gdn_component(self, stage, value, indices=None):\n"
COMPONENT_TAP = """        if ".layers.2." in self.prefix:
            from spec_state_boundary import capture_focal_component
            capture_focal_component(stage, value, indices)
"""
PROJECTION = """        output, _ = self.out_proj(core_attn_out.flatten(-2))
        return output

    def forward_hip("""
PROJECTION_TAP = """        output, _ = self.out_proj(core_attn_out.flatten(-2))
        self._radiance_gdn_component("output-projection", output)
        return output

    def forward_hip("""


LAYER25_ENTRY_ANCHOR = """        if ".layers.2." in self.prefix:
            from spec_state_boundary import capture
            capture(self, attn_metadata, qkvz, ba, "layer2-entry")
"""
LAYER25_ENTRY = LAYER25_ENTRY_ANCHOR.replace(".layers.2.", ".layers.25.").replace("layer2-entry", "layer25-entry")
LAYER25_POST = OBSERVER.replace(".layers.2.", ".layers.25.").replace("attn_metadata)", "attn_metadata, 25)")
LAYER25_COMPONENT = COMPONENT_TAP.replace(".layers.2.", ".layers.25.").replace("indices)", "indices, layer=25)")


def install(source, *, components=False, layer25=False):
    if source.count(ANCHOR) != 1 or OBSERVER in source:
        raise ValueError("expected one unmodified GDN post-core diagnostic anchor")
    updated = source.replace(ANCHOR, OBSERVER + ANCHOR)
    if layer25:
        if not components or updated.count(LAYER25_ENTRY_ANCHOR) != 1:
            raise ValueError("layer 25 requires components and the existing passive entry anchor")
        updated = updated.replace(LAYER25_ENTRY_ANCHOR, LAYER25_ENTRY_ANCHOR + LAYER25_ENTRY)
        updated = updated.replace(OBSERVER, OBSERVER + LAYER25_POST)
    if components:
        if updated.count(COMPONENT) != 1 or updated.count(PROJECTION) != 1:
            raise ValueError("expected unique GDN component and output projection anchors")
        updated = updated.replace(COMPONENT, COMPONENT + COMPONENT_TAP + (LAYER25_COMPONENT if layer25 else ""))
        updated = updated.replace(PROJECTION, PROJECTION_TAP)
    compile(updated, "qwen_gdn_linear_attn.py", "exec")
    return updated


def extend_layer_trace(source, layer):
    """Reuse a verified passive layer-25 capture path at another pinned GDN layer."""
    if type(layer) is not int or not 0 <= layer < 40 or layer in (2, 25):
        raise ValueError("invalid additional GDN trace layer")
    for template in (LAYER25_ENTRY, LAYER25_POST, LAYER25_COMPONENT):
        if source.count(template) != 1:
            raise ValueError("missing unique passive layer-25 trace anchor")
        addition = re.sub(r"(?<![0-9])25(?![0-9])", str(layer), template)
        if addition in source:
            raise ValueError("GDN layer trace already installed")
        source = source.replace(template, template + addition)
    compile(source, "qwen_gdn_linear_attn.py", "exec")
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--components", action="store_true")
    parser.add_argument("--layer25", action="store_true")
    args = parser.parse_args()
    args.destination.write_text(install(args.source.read_text(), components=args.components, layer25=args.layer25))
