# IE-027 runtime on the helper 0.35 stack

Research build only. Keep the two release jobs and the reference
image unchanged. This directory targets the exact installed helper
tree. It does not claim that RC1 qualification transfers.

Starting from !113 ac6d9489, merge main 3187578c (IE-027 R181).
Use the three installed trees for the port. Compare the helper
image with d08e2271326f and 06c64520c3f4 using the 52 paths in
the original RC1 output ledger. Check the old input against the
actual d08e image, which differs from prepared.sha256 on ngram_embedding.
The 0.35 embedding already implements that change. Preserve all
29 new modules byte for byte. Of 23 existing paths, 13 need edits.
Keep 0.35 schema normalization and deep-copy behavior, apply the
stricter RC1 Quark architecture guard and avoid registering the
same RDNA4 helper twice.

The first port failed TorchDynamo on ContextVar.get while tracing
an unconfigured certified-prefill probe. Only enter either BF16
probe if at least one of its two environment keys is present.
The existing manifest validator still rejects incomplete inputs.
Keep mixed verification, QSA stable ties and target draws separate.

Build from upstream/vllm-qwen4-engram on ai-deploy. Verify both
image IDs before assigning local build aliases. The patch utility
comes from the retained base through a read-only build mount.
No model paths or GPU devices are required.

```bash
sudo -n docker tag sha256:d08e2271326f6870d62d304e7eedd63b50bad004494b4473135ef1e1c6f4db1f radiance-local:helper-patch-d08e2271326f
sudo -n docker tag sha256:e4bf18987a63165bcf2fbc800fddb6607d04448a5ee71d25c16248b3ec5dfee5 radiance-local:helper035-e4bf1898
sudo -n docker build --pull=false --network none --build-arg HELPER_IMAGE=radiance-local:helper035-e4bf1898 -t radiance-local:helper035-ie027-b -f v035/Dockerfile .
```

The workstation source image 45227477f526 and ai-deploy import
e4bf18987a63 have the same ordered 53 filesystem layer digests
and canonical Docker Config. The manifest IDs differ. Check the
installed Python input and output ledgers during every build.
Use an explicit vllm serve entrypoint and the experimental
configuration. No deployment or release tags are changed.
