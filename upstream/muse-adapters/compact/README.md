# Trial 535 • lossless native transport

This optional CPU codec is for users who already have the original
[Meta INT4 checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/tree/a40eef960bfbb0afd41ced4ba1fc168f46d968bf).
It reconstructs the original native replacement adapter. It cannot use an
IQR file as its base or save inference memory. Users with only IQR weights
should use an IQR overlay instead of downloading the INT4 checkpoint solely
to decode this file.

## Run

Use Linux, Python 3.11+, NumPy, the zstd executable, trusted inputs and a
destination filesystem supporting hard links. Budget 1.49 GB for restoration.
Use fresh output names. The original adapter is available from
[the native adapter repository](https://huggingface.co/magiccodingman/Muse-Glimmer-1.5-30B-INT4-QAD-Uncensored-Adapter).

```bash
python3 -m unittest test_delta
python3 delta.py pack "$INT4_DIR" "$NATIVE_ADAPTER" trial535.native.xor.zst
python3 delta.py restore "$INT4_DIR" trial535.native.xor.zst restored.safetensors
cmp "$NATIVE_ADAPTER" restored.safetensors
```

The decompressed stream begins with the original safetensors header, including
its length. Its payload is a bytewise XOR against the corresponding named
tensors in the original shards in adapter offset order. Do not load this
intermediate as weights. The tool checks shape, dtype, size, touched base
bytes and reconstructed SHA-256 before linking the output. It does not
authenticate unrelated tensors or replace an operator's base model check.

## Measurements

Two CPU pack/restore runs reproduced the native file byte for byte.
The compressed digest below uses Zstandard CLI v1.5.7 at level 5 with one
worker. Other encoder versions may produce different compressed streams.

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| Native | 1,486,592,152 | `5a96309239365ba5189cc3a3032e94d6e5e796599368dabe01204f0a38fc8e54` |
| Compressed | 52,172,490 | `d401a65c94f27bdb5bc737fa98c27c787eea43b9f6a38ff99a0a860df9da8e7f` |

Of the 1,441,529,856 packed code bytes, only 27,628,054 changed.
Scale and offset planes each occupy 22,523,904 bytes, with 3,329,412 and
2,632,400 changed respectively. The codec saves 96.49% in transit without
assuming equal scales. The reconstructed adapter retains every trained
fractional offset and every edited byte.

## Smaller representation considered

The historical pre-projection factor archive measured 10,772,888 bytes
(SHA-256 `b2fbc174b4d81cfd2714abceb2bdbc4f652408f8b4bc565d9a49160b546ea337`).
It contains 36 FP32 factor pairs of rank four. The attention inputs have
4,096 columns and FFN inputs have 19,968. Each output has 6,656 rows.
The historical producer used orth mode, then fit groups of 256, including
fractional offsets, scales and code selection scored after BF16 rounding.
The original GPU replay matched the decoded-weight hash. That result relies
on numeric replay and does not establish byte identity from a generic LoRA
layer or unrelated runtime. The XOR method avoids this dependency.
