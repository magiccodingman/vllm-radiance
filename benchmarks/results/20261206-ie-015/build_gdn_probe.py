"""Insert private instrumentation at exact anchors in the retained GDN source."""
from pathlib import Path
import sys

from build_deferred_probe import insert


if __name__ == "__main__":
    path = Path(sys.argv[1])
    insert(path, "        a = a[:num_actual_tokens]\n\n        # 1. Convolution sequence transformation\n", '''
        from ie015_gdn_probe import entry
        entry(self, attn_metadata, conv_state, ssm_state, mixed_qkv, a, b)

''', before=True)
    insert(path, "        # 2. Recurrent attention\n\n        # 2.1: Process the multi-query part\n", '''
        from ie015_gdn_probe import prepared
        prepared(self, query_non_spec, key_non_spec, value_non_spec, g_non_spec, beta_non_spec,
                 route="split-mixed" if split_non_spec else "unsplit",
                 backend=self.gdn_prefill_backend, checkpoints=attn_metadata.checkpoint is not None)

''', before=True)
    insert(path, '        self._radiance_gdn_component("core-before-norm", core_attn_out)\n', '''
        from ie015_gdn_probe import component
        component(self, "core", core_attn_out)
        component(self, "gate-z", z)
''', before=True)
    insert(path, '        self._radiance_gdn_component("gated-norm", core_attn_out)\n',
           '        component(self, "gated-norm", core_attn_out)\n')
    old = '        output, _ = self.out_proj(core_attn_out.flatten(-2))\n        return output\n'
    source = path.read_text()
    if source.count(old) != 1:
        raise ValueError("unexpected output projection anchor")
    source = source.replace(old, old.replace("        return output", '        component(self, "output", output)\n        return output'), 1)
    compile(source, str(path), "exec")
    path.write_text(source)
