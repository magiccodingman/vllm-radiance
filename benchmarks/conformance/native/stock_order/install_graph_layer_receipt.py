"""Install the optional FULL graph decoder boundary receipts into private overlays."""
from pathlib import Path
import sys

from install_expanded_window import patch


def install(root):
    patch(root / "model.py", (
        ('def _phase2_width_layer_capture(layer, stage, value, positions, input_ids):',
         '''def _phase2_width_layer_capture(layer, stage, value, positions, input_ids):
    if getattr(layer, "radiance_graph_layer_buffers", None) is not None:
        from graph_layer_receipt import capture
        capture(layer, stage, value)'''),
    ))
    patch(root / "rad_dot_projection_policy.py", (
        ("import torch\n    from vllm.distributed", "import os\n    import torch\n    from vllm.distributed"),
        ("    if admitted(\n", """    prefill_trial = (
        os.getenv("RADIANCE_IE024_BLOCK7_Q_ONLY") == "1"
        and indexer.prefix.endswith(".layers.7.self_attn.indexer")
        and tuple(rows.shape) in ((2846, 2048), (2853, 2048))
    )
    if admitted(
"""),
        ('            and prefix.endswith(".layers.35.self_attn.indexer")',
         """            and (
                (prefix.endswith(".layers.35.self_attn.indexer") and input_shape in ((1418, 2048), (1421, 2048)))
                or (prefill_trial and prefix.endswith(".layers.7.self_attn.indexer")
                    and input_shape in ((2846, 2048), (2853, 2048)))
            )"""),
        ("            and input_shape in ((1418, 2048), (1421, 2048))\n", ""),
        ("weight_contiguous):", "weight_contiguous, prefill_trial=False):"),
        ("weight_contiguous=layer.weight.is_contiguous(),",
         "weight_contiguous=layer.weight.is_contiguous(), prefill_trial=prefill_trial,"),
        ("        stock, bias = layer(rows)", """        if prefill_trial:
            context.radiance_ie024_prefill_q_only = True
        stock, bias = layer(rows)"""),
    ))
    patch(root / "qsa-indexer.py", (
        ("""        if os.environ.get("RADIANCE_RAD_DOT_PROJ_001") == "1":
            from rad_dot_projection_policy import project

            qk, _ = project(self, hidden_states, enabled=True)
        else:
            qk, _ = self.index_qk_proj(hidden_states)""",
         """        from trace_prefill_projection import trace

        with trace(self, hidden_states):
            if os.environ.get("RADIANCE_RAD_DOT_PROJ_001") == "1":
                from rad_dot_projection_policy import project

                qk, _ = project(self, hidden_states, enabled=True)
            else:
                qk, _ = self.index_qk_proj(hidden_states)"""),
        ("        return qk.split(\n", "        raw_q, raw_k = qk.split(\n"),
        ("    def project_qk(\n",
         """        if self.layer_id == 7:
            from prefill_selector_receipt import capture_projection
            capture_projection(self, hidden_states, raw_q, raw_k)
        return raw_q, raw_k

    def project_qk(
"""),
        ("        if self.layer_id == 7:\n            from prefill_selector_receipt import capture_projection",
         """        if os.getenv("RADIANCE_QSA_GROUP_PRODUCER") == "1":
            from qsa_group_producer import record

            record(self, "projection", hidden_states, raw_k)
            record(self, "query-projection", hidden_states, raw_q)
        if os.getenv("RADIANCE_QSA_PROJECTION_PANEL") == "1":
            from qsa_group_producer import record_projection_panel

            record_projection_panel(self, hidden_states, raw_q, raw_k)
        if self.layer_id == 7:
            from prefill_selector_receipt import capture_projection"""),
        ("        normalized = self.normalize_compressed_keys(pooled, first_positions)",
         """        normalized = self.normalize_compressed_keys(pooled, first_positions)
        import os

        if os.getenv("RADIANCE_QSA_GROUP_PRODUCER") == "1":
            from qsa_group_producer import record

            record(self, "compression", pooled, normalized,
                   metadata=(raw_metadata, compressed_metadata), first_positions=first_positions)"""),
        ("        from .ops.qsa import qsa_select_paged_tokens",
         """        from .ops.qsa import qsa_select_paged_tokens
        from prefill_selector_receipt import selector_layer"""),
        ("            trace_selector=self.layer_id == 35,",
         """            trace_selector=self.layer_id == 35,
            trace_prefill_selector=self.layer_id == selector_layer(),"""),
    ))
    patch(root / "profile-qsa.py", (
        ("    trace_selector: bool = False,",
         "    trace_selector: bool = False,\n    trace_prefill_selector: bool = False,"),
        ("        context = capture()\n    rows = q.shape[0]",
         """        context = capture()
    if trace_prefill_selector:
        from ie016_selector_probe import inputs, record
        from prefill_selector_receipt import capture as capture_prefill
        import os

        context = capture_prefill(focal_position=int(os.getenv(
            "RADIANCE_QSA_SELECTOR_PREFILL_POSITION", "10974"
        )))
    rows = q.shape[0]"""),
    ))
    patch(root / "qsa.py", (
        ("def _ie015_qsa_boundary(layer, stage, value):",
         """def _ie015_qsa_boundary(layer, stage, value):
    from graph_layer_receipt import capture_qsa_prefill_boundary
    capture_qsa_prefill_boundary(layer, stage, value)"""),
    ))
    patch(root / "model_runner.py", (
        ("                    get_forward_context().radiance_trace_requests = trace_rows",
         """                    get_forward_context().radiance_trace_requests = trace_rows
                    graph_trial = self.radiance_graph_projection
                    if (graph_trial is not None and graph_trial.layer_receipt is not None
                            and graph_trial.plan and trace_rows):
                        positions = input_batch.positions.tolist()
                        from qwen_r9700_lab.projection_ownership import projection_owner
                        get_forward_context().radiance_gdn_prefill_rows = {
                            row: (request, positions[row]) for row, request in trace_rows.items()
                            if projection_owner(request, graph_trial.plan) is not None
                        }"""),
    ))
    patch(root / "qwen_gdn_linear_attn.py", (
        ("        decode_tokens, *, after=False\n    ):",
         "        decode_tokens, *, after=False, radiance_operands=None\n    ):"),
        ("                num_decode_tokens if split_non_spec else 0, after=False,",
         """                num_decode_tokens if split_non_spec else 0, after=False,
                radiance_operands=(
                    dict(q=query_non_spec, k=key_non_spec, v=value_non_spec, g=g_non_spec, beta=beta_non_spec)
                    if getattr(self, "radiance_graph_prefill_root", None) is not None else None
                ),"""),
        ('        if ".layers.0." not in self.prefix:\n            return\n        context = get_forward_context()',
         """        if getattr(self, "radiance_graph_prefill_root", None) is not None:
            from graph_layer_receipt import capture_gdn_prefill
            capture_gdn_prefill(self, pool, slots, starts, has_initial_state, token_indices,
                                decode_tokens, get_forward_context(), after=after, operands=radiance_operands)
        if ".layers.0." not in self.prefix:
            return
        context = get_forward_context()"""),
        ('        if ".layers.0." not in self.prefix:\n            return\n        witnesses =',
         """        if getattr(self, "radiance_graph_gdn_entry", None) is not None:
            from graph_layer_receipt import capture_gdn_entry
            capture_gdn_entry(self, pool, slots, starts, accepted=accepted, after=after)
        if ".layers.0." not in self.prefix:
            return
        witnesses ="""),
        ("    def _radiance_gdn_component(self, stage, value, indices=None):",
         """    def _radiance_gdn_component(self, stage, value, indices=None):
        if getattr(self, "radiance_graph_gdn_buffers", None) is not None:
            from graph_layer_receipt import capture_gdn
            capture_gdn(self, stage, value, indices)"""),
    ))
    patch(root / "graph_projection_runtime.py", (
        ("        self.norm_seen = None", "        self.norm_seen = None\n        self.layer_receipt = None"),
        ("        modules = tuple(model.modules())",
         """        modules = tuple(model.modules())
        if os.getenv("RADIANCE_GRAPH_LAYER_RECEIPT") == "1":
            from graph_layer_receipt import GraphLayerReceipt
            self.layer_receipt = GraphLayerReceipt(ROOT, modules)"""),
        ("    def record_norm_dispatch(self, batch, graph_mode):",
         """    def record_norm_dispatch(self, batch, graph_mode):
        if self.layer_receipt is not None:
            self.layer_receipt.record(batch, graph_mode, self.mask.active)"""),
    ))


if __name__ == "__main__":
    install(Path(sys.argv[1]))
