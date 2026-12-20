"""Stage eager-only cache page observations on the exact qualified worker."""

import argparse
import hashlib
from pathlib import Path

WORKER_SHA = "b5bde6b2a7f3db9bc9be6b8406907bd5c95d092d9a585c62cdb61c58fcf15a57"
QSA_SHA = "d035b321ae01586d999b4e65b265560bf90d0c2c019383badc69385638ead928"
ANCHOR = "                        model_output = self.model(**model_inputs)\n"
TAP = """                        if not dummy_run:
                            from vllm.v1.worker.gpu.radiance_cache_page_observer import observe, mark_attention_scope
                            mark_attention_scope(input_batch, "{phase}")
                            observe(self, input_batch, block_tables, attn_metadata, scheduler_output, "{phase}")
"""


def stage(source):
    if hashlib.sha256(source).hexdigest() != WORKER_SHA:
        raise ValueError("Cache observation worker fingerprint changed")
    text = source.decode()
    if text.count(ANCHOR) != 1:
        raise ValueError("Expected one eager forward anchor")
    updated = text.replace(ANCHOR, TAP.format(phase="before") + ANCHOR + TAP.format(phase="after"))
    compile(updated, "model_runner.py", "exec")
    return updated


def stage_attention(source):
    if hashlib.sha256(source).hexdigest() != QSA_SHA:
        raise ValueError("QSA observation source fingerprint changed")
    text = source.decode()
    def tap(anchor, site, operand, *, before=False, count=1):
        nonlocal text
        if text.count(anchor) != count:
            raise ValueError(f"QSA observation anchor moved for {site}")
        indent = anchor[:len(anchor) - len(anchor.lstrip())]
        hook = indent + f'cache_attention_tap(self.layer_name, "{site}", {operand})\n'
        text = text.replace(anchor, hook + anchor if before else anchor + hook)
    text += "\nfrom vllm.v1.worker.gpu.radiance_cache_page_observer import attention_tap as cache_attention_tap\n"
    tap("        qkv, _ = self.qkv_proj(hidden_states)\n", "qkv-input", "hidden_states", before=True)
    tap("        num_tokens = hidden_states.shape[0]\n        encoded_layer_name", "qkv", "qkv", before=True)
    tap("        impl = self.impl\n        if main_outputs is None:", "selection", "selected", before=True)
    tap("        assert query is not None\n        impl.forward(", "query", "query", before=True)
    for indent in ("            ", "        "):
        anchor = f"{indent}output, _ = self.o_proj(flat_output)\n{indent}return output\n"
        if text.count(anchor) != 1:
            raise ValueError("QSA output projection observer anchor moved")
        text = text.replace(anchor, f"{indent}cache_attention_tap(self.layer_name, 'projection-input', flat_output)\n"
                            f"{indent}output, _ = self.o_proj(flat_output)\n"
                            f"{indent}cache_attention_tap(self.layer_name, 'projection-output', output)\n"
                            f"{indent}return output\n")
    compile(text, "qsa.py", "exec")
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--attention", action="store_true")
    args = parser.parse_args()
    with args.output.open("x") as output:
        output.write((stage_attention if args.attention else stage)(args.source.read_bytes()))
