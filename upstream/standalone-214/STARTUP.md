# Muse vision startup on R9700

The profile resolver recognizes the original Efficient DF vision file and its
Trial 535 vision derivative, plus the refreshed INT4 QAD IQR V4 hashes in
[iqr-v4.json](iqr-v4.json). A named profile only previews a
plan. Use the actual file for a verified bundle. The separate ABI 54 runtime
requires the exact layout in profile.json. For refreshed IQ4R V4, use the
[concurrency build](CONCURRENCY.md) with the topology-specific file pins
in concurrency.json. The original speed files still apply to other profiles.
The resolver checks identity, not the physical storage under a container mount.

```sh
python3 tools/performance.py --model muse-int4-iq4r-v4
python3 tools/performance.py --model muse-int4-efficient-vision
python3 tools/performance.py --model muse-int4-efficient-trial535-vision
python3 tools/performance.py --model "$VISION_RAD" --assets "$ASSETS" --experimental --format bundle
```

Mount the file on **local NVMe** as /models/muse.rad. Disk placement reads
from that file wherever you put it. A network mount could delay all ranks.
The bundle provides the server settings and process environment. Preserve the
loopback bind and provide RAD_TRIAL_KEY privately. For refreshed IQ4R V4 TP2 on disk with at least 32 GiB
available RAM, build the [returning core](WARM.md) on top of the concurrency
kit. This default allows 32 requests with a 12 GiB host prefix cache.
Use a 40 GiB container. For the standard vision profile (`--route cold`
on this model and topology), use four slots, 262144 maximum model length, 4096 maximum patches
and INT8 KV. Check headroom under your actual workloads. The returning settings also apply in text mode. The resolver does not start a service or modify existing configs.

## Starting with a separate configuration

For a deployment using a prebuilt standalone runtime, generate a new directory.
Choose TP 1 or 2. Add --fleet only for the original plus Trial 535 under
/models/trial535.rad. The fleet can switch between models. Keep access control
at the gateway. The manual generator assumes you supply these exact artifacts.

```sh
python3 tools/muse_vision.py vision-start --tp 2 --fleet
# On the configured standalone host, with models, template and API key in place
set -a
. ./vision-start/tower.env
set +a
radiance --config vision-start/config.yaml --check
radiance --config vision-start/config.yaml
```

For Docker use --env-file vision-start/tower.env and mount the generated
config read-only. Keep the matching /recipes/muse-false.jinja. Use the
standalone entrypoint and device selection from the verified bundle.
The five-minute hold is a process environment setting. YAML alone keeps
the upstream 30-second timer. Set RADIANCE_TOWER_DISK_HOLD_MS before
generation to override it. Use --placement ram or --placement vram for
manual configurations, or --set vision-tower-placement=ram or vram in
the resolver. Remove stale environment overrides when changing modes.

The [measurements](GPU.md) used upstream's 30-second timer. One 3.58 GiB
read took 0.55 s. Cold response was 2.33 s and a subsequent image took
1.60 s. The five-minute default is a reuse policy, not a new benchmark.
Budget pinned host memory while towers are held. Use RAM for repeated
latency-sensitive requests or slow storage. Historical auto, ram, disk and
vram benchmark controls in variants.py remain unchanged.

## Docker release contents

The stable vLLM image carries the standalone **source kit**. It does not
replace the entrypoint or include model weights, a compiler environment,
prebuilt ABI 54 plugins or private service configuration. Extract without
starting the image. Use a fresh directory.

```sh
cid=$(docker create magiccodingman/vllm-radiance:latest)
docker cp "$cid:/opt/radiance-kit" ./radiance-kit
docker rm "$cid"
cd radiance-kit
python3 tools/muse_vision.py vision-start --tp 2
```

Use Python 3.11+ and PyYAML. Follow [the pinned build](README.md) from the
extracted root or the full repository. For a dedicated numerical text build
apply the [numerical patch](INVARIANCE.md) before compilation. Keep its
separate binary home. The text numerical qualification does not cover
vision. Use the repository for the complete benchmark harness and receipts.
