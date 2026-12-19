from pathlib import Path
from hashlib import sha256

def patch(name,pin,anchor,change):
    src=Path(name+".orig").read_text()
    assert sha256(src.encode()).hexdigest()==pin and src.count(anchor)==1
    src=src.replace(anchor,change)
    compile(src,name+".py","exec")
    Path(name+".py").write_text(src)

point="    token = _rows.set(pair)"
patch("mixed","fa7de2c30114dfb28970b0cf2160b6f82dfa8edf7815c48b0abef2728876e369",point,'''    elif (_ENABLED and mode == "NONE" and batch.num_reqs == batch.num_reqs_after_padding == 2
          and batch.num_tokens == batch.num_tokens_after_padding
          and list(batch.is_prefilling_np) == [True, True]
          and list(batch.cu_num_logits_np) == [0, 1, 2]
          and len(set(batch.req_ids)) == 2):
        left, right = map(int, batch.prefill_len_np)
        if (min(left, right) > 8 and left + right == batch.num_tokens
                and list(batch.query_start_loc_np) == [0, left, left + right]):
            pair = (batch.num_tokens, left)
''' + point)
patch("norm","198f5054e17138f25b827233f5fff6f6a6a6240b4fb651f7397494ecb0a2e715","width in (1, 4)","width > 0")
patch("qsa","6ff77ac34096346c1d19ba99b2ed30bed6abb3eed226c67fd320e4a4b515c31f","width in (1, 4)","width > 0")
