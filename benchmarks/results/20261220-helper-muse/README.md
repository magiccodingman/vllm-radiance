# Muse Glimmer 1.5 30B on ai-deploy

Research on the two Radeon AI PRO R9700 cards. Base 9fa202f6.
The comparison uses Danielkgr's [IQ4R](https://huggingface.co/Danielkgr/Muse-Glimmer-1.5-30B-IQ4R-Radiance/tree/b2cc2604d3030ede81749d50f21e8d001f5c7340)
and [IQ8R](https://huggingface.co/Danielkgr/Muse-Glimmer-1.5-30B-IQ8R-Radiance/tree/dc1fe61cf34d65a9d997602ff489d0d9d219d5a1).
See profile.py for the exact SHA256 values and container. Keep the
license, usage policy, model card and checksums beside each model.

The reference engine is standalone StillDeadcode Radiance 2.11.0 with
media decoding. No production changes. The first comparison uses
the published 15-token DFlash2 limit, exact TP, INT8 KV and 2048 batch
with additional GPU headroom. Screen smaller draft depths and target
alone before selecting the longer context trials. Use independent
token histories for capacity and a separate primed history for reuse.
Record concurrent peak, stream overlap and completion rate separately.
