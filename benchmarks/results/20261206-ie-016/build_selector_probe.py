"""Apply opt-in selector capture to the retained layer-35 forensic overlay."""
from pathlib import Path
import sys


def replace(source, anchor, replacement):
    if source.count(anchor) != 1:
        raise ValueError(f"expected unique selector overlay anchor: {anchor!r}")
    return source.replace(anchor, replacement, 1)


def apply(path, changes):
    text = path.read_text()
    for anchor, result in changes:
        text = replace(text, anchor, result)
    compile(text, str(path), "exec")
    path.write_text(text)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    apply(root / "qsa-indexer.py", [
        ("            has_prefill=metadata.num_prefills > 0,\n",
         "            has_prefill=metadata.num_prefills > 0,\n            trace_selector=self.layer_id == 35,\n"),
    ])
    path = root / "profile-qsa.py"
    all_source = path.read_text()
    prefix, rest = all_source.split("def qsa_select_paged_tokens(", 1)
    body, tail = rest.split("\ndef qsa_sparse_paged_attention(", 1)
    changes = [
        ("    has_prefill: bool = False,\n", "    has_prefill: bool = False,\n    trace_selector: bool = False,\n"),
        ("    rows = q.shape[0]\n", """    context = None
    if trace_selector:
        from ie016_selector_probe import capture, inputs, record
        context = capture()
    rows = q.shape[0]
"""),
        ("        blocks = blocks_buffer[: row_end - row_start]\n", """        trace_row = context[2] if context is not None else -1
        if row_start <= trace_row < row_end:
            local = trace_row - row_start
            inputs(context, q[trace_row], k_cache, page_table,
                   token_to_req[trace_row:trace_row + 1], query_positions, sequence_lengths,
                   visible_blocks[local:local + 1], logits[local],
                   columns=columns, rows=rows, scored_rows=row_end - row_start,
                   column_stride=logits.stride(0), chunk_offset=row_start,
                   compress_ratio=compress_ratio, token_topk=token_topk, block_topk=block_topk,
                   backend=("aiter-flydsl" if flydsl else "aiter") if use_aiter else "triton",
                   stable_sort=_RADIANCE_QWEN4_INVARIANT_KV and not current_platform.is_cuda())
        blocks = blocks_buffer[: row_end - row_start]
"""),
        ("        expand_qsa_block_indices_cuda(\n", """        if row_start <= trace_row < row_end:
            record(context, "blocks", blocks[trace_row - row_start])
        expand_qsa_block_indices_cuda(
"""),
        ("\n    return out\n", """
    if context is not None:
        record(context, "selected", out[context[2]])
    return out
"""),
    ]
    for a, b in changes:
        body = replace(body, a, b)
    source = prefix + "def qsa_select_paged_tokens(" + body + "\ndef qsa_sparse_paged_attention(" + tail
    compile(source, str(path), "exec")
    path.write_text(source)
    anchor = "            state[1].flush(ROOT / f'{state[0]}-rank-{rank}.jsonl')\n"
    apply(root / "ie015_probe.py", [(anchor, anchor + """
            from ie016_selector_probe import drain
            drain(state[1], ROOT / f'{state[0]}-selector-rank-{rank}.pt')
""")])
