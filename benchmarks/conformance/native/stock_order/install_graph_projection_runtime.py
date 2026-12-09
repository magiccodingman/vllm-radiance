"""Stage the experimental runtime in private copies of the pinned worker sources."""
from pathlib import Path
import sys

from install_expanded_window import patch


def install(root):
    patch(root / "model_runner.py", (
        ("        self.fast_prefill: FastPrefillHelper | None = None", """
        from os import getenv
        self.radiance_graph_projection = None
        if getenv("RADIANCE_GRAPH_PROJECTION_TRIAL") == "1":
            from graph_projection_runtime import GraphProjectionRuntime
            self.radiance_graph_projection = GraphProjectionRuntime(self.max_num_tokens, self.device)
        self.fast_prefill: FastPrefillHelper | None = None""".lstrip("\n")),
        ("            log_layer_backends(self.model, self.vllm_config.model_config)",
         """            if self.radiance_graph_projection is not None:
                self.radiance_graph_projection.bind(self.model)
            log_layer_backends(self.model, self.vllm_config.model_config)"""),
        ("        # Run model.\n        if batch_desc.cg_mode == CUDAGraphMode.FULL:",
         """        if self.radiance_graph_projection is not None:
            if self.use_pp or self.pcp_manager is not None or ubatch_state is not None:
                raise RuntimeError("unsupported graph projection trial layout")
            self.radiance_graph_projection.refresh(input_batch, batch_desc.cg_mode)
        # Run model.
        if batch_desc.cg_mode == CUDAGraphMode.FULL:"""),
    ))
    patch(root / "experimental_hc.py", (
        ('def trace(layer, boundary, value, positions):',
         '''def trace(layer, boundary, value, positions):
    from graph_projection_runtime import GRAPH_TRIAL
    if GRAPH_TRIAL:
        return'''),
        ("    if (not native and not routing_token()) or len(x) == 1:",
         """    from graph_projection_runtime import choose, graph_mask
    mask = graph_mask(module, x)
    if (mask is None and not native and not routing_token()) or len(x) == 1:"""),
        ("    if native:\n        from natural_projection_scope import replace_rows",
         """    if mask is not None:
        return choose(mask, lowrank, project(x, w[:256]))
    if native:
        from natural_projection_scope import replace_rows"""),
    ))
    patch(root / "gdn_family_probe.py", (
        ("    if identifier is None:\n        return stock()",
         """    if identifier is None:
        return stock()
    from graph_projection_runtime import choose, graph_mask
    mask = graph_mask(layer, x)
    if mask is not None:
        descriptor = family_descriptor(layer, x, bias)
        if descriptor == dict(shape=[2048, 2048], strides=[2048, 1],
                              dtype="torch.bfloat16", weight_dtype="torch.bfloat16",
                              input_width=2048, input_stride=1, method="UnquantizedLinearMethod",
                              bias=False, parallel=True, reduce=True, tp=2):
            return choose(mask, stock(), project(x, layer.weight))
        return stock()"""),
    ))
    patch(root / "shared_gate_family.py", (
        ("    native = selected(len(x))\n    if site is None or (coord is None and not native):",
         """    native = selected(len(x))
    from graph_projection_runtime import choose, graph_mask
    mask = graph_mask(layer, x)
    if site is None or (coord is None and not native and mask is None):"""),
        ('    manifest = ROOT / "ie022-shared-qualified.json"',
         '''    if mask is not None:
        output, bias = layer(x)
        if supported:
            output = choose(mask, output, project_shared_gate(x, layer.weight))
        return output, bias
    manifest = ROOT / "ie022-shared-qualified.json"'''),
    ))

    install_fixed_norm(root)


def install_fixed_norm(root):
    source = root / "qwen_gdn_linear_attn.py"
    if "from graph_projection_runtime import FIXED_NORM_TRIAL" in source.read_text():
        raise ValueError("graph fixed norm route is already installed")
    patch(source, (
        ('        core_attn_out = self.norm(core_attn_out, z)\n        self._radiance_gdn_component("gated-norm", core_attn_out)',
         """        from graph_projection_runtime import FIXED_NORM_TRIAL
        if FIXED_NORM_TRIAL:
            from fixed_gdn_norm import graph_owned_norm
            core_attn_out = graph_owned_norm(self, core_attn_out, z)
        else:
            core_attn_out = self.norm(core_attn_out, z)
        self._radiance_gdn_component("gated-norm", core_attn_out)"""),
    ))

    install_norm_audit(root)


def install_norm_audit(root):
    patch(root / "model_runner.py", (
        ("        self.kv_connector.finish_forward()\n\n        if self.is_last_pp_rank:",
         """        if self.radiance_graph_projection is not None:
            self.radiance_graph_projection.record_norm_dispatch(input_batch, batch_desc.cg_mode)
        self.kv_connector.finish_forward()

        if self.is_last_pp_rank:"""),
    ))


if __name__ == "__main__":
    install(Path(sys.argv[1]))
