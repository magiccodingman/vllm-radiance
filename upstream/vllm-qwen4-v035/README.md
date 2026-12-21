# Released Qwen4 on the vLLM 0.35 source tag

Run `bash /path/to/prepare.sh` inside a fresh detached vLLM checkout at
`4cc0dd4cb95e7cbe783e2532778520cfda95b914`. Requires Git and sha256sum.
This is a selective Apache-2.0 source port of Thien Tran's
[vLLM #71659](https://github.com/vllm-project/vllm/pull/71659),
`937ab3837e9b19af5e79681c800e3c2edd3920e5` relative to
`3b3bb72912d7c3e4e3e4951e3087b0ae10109f78`. Keep upstream attribution,
license and file headers. Refresh from that commit's parent diff via
`git apply --3way --index` in a checkout containing both histories. Resolve
Rust renderer, parser, tokenizer and CLI conflicts against the release,
preserving existing renderer names and QwenCoder special markers. Export
`git diff --cached --binary` before applying the two ROCm patches.
The Rust CLI has separate tests and is outside the Python wheel smoke claim.

The second and third inputs reuse the [Engram provenance](../vllm-qwen4-engram/SOURCE_PROVENANCE.json)
and original DFlash2 patch. Never apply the old runtime Dockerfile on top.
The final AMD model and direct reader match the prior source fingerprints.
The config hash is specific to 0.35. The resulting Git tree before build
tool rewrites is `fc87a1e36039e9e523ee27ed0160a5d24e76f017`.
On a future release with the native registration, first compare upstream
behavior and retire redundant hunks. Do not double-apply this import.

Exact upstream Apache-2.0 diffs (including the pinned allocator test) follow
the ROCm taps in this order. Refresh from the immutable commit URLs.

- [#59848](https://github.com/vllm-project/vllm/commit/5518b85794cd8c9c862479f9d4bc7045b4e6c5b9.diff) adds exact-size registered host storage.
- [#72527](https://github.com/vllm-project/vllm/commit/b052dcda175ed3cd9c912dce9ee367c4a54db757.diff) extends the registration to ROCm.

These affect pinned RAM only. Registration failure can return to the old
power-of-two allocator. Check real host allocation and logs before full-size
RAM tests. Never assume the saving when budgeting KV or running disk mode.
