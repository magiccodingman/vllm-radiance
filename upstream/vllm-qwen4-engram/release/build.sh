#!/usr/bin/env bash
# CI builds a new image. The qualified local image is never retagged.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
work=$(mktemp -d)
builder="rc1-${CI_JOB_ID:?}"
parent="radiance-integrated:$CI_JOB_ID"
rev=$(python3 -c 'import json; print(json.load(open("../SOURCE_PROVENANCE.json"))["base_commit"])')
base=vllm/vllm-openai-rocm@sha256:e5babe13cc8ac4e094e86137090864bef6a7f6d32330d54e7d82a8011dde8654
git init -q "$work/source"
git -C "$work/source" fetch --depth=1 https://github.com/vllm-project/vllm.git "$rev"
bash ../prepare-source.sh "$work/source" "$work/context"
docker buildx create --name "$builder" --driver docker-container
cleanup() {
  docker buildx rm "$builder" || true
  docker image rm "$parent" || true
  rm -rf "$work"
}
trap cleanup EXIT
(
  cd "$work/context"
  STACK_IMAGE="$base" RUNTIME="$base" CI_ARCH=gfx1201 \
    VLLM_VERSION=0.34.1rc1.dev0+g937ab3837 TAG="$parent" \
    docker buildx bake --builder "$builder" -f docker/docker-bake-rocm.hcl \
      vllm-openai --set vllm-openai.args.ARCH=gfx1201 --progress=plain --load
)
docker buildx build --builder default --network none --provenance=false \
  --build-arg "INTEGRATED_IMAGE=$parent" \
  --label "org.opencontainers.image.revision=${CI_COMMIT_SHA:?}" \
  --label "org.opencontainers.image.source=${CI_PROJECT_URL:?}" \
  --tag "${IMAGE_NAME:?}:qwen4-${VERSION_SERIES:?}.${CI_PIPELINE_IID:?}" \
  --tag "$IMAGE_NAME:qwen4-sha-${CI_COMMIT_SHA:0:12}" \
  --metadata-file "$CI_PROJECT_DIR/qwen4-image.json" --push .
cd "$CI_PROJECT_DIR"
digest=$(jq -er '."containerimage.digest"' qwen4-image.json)
docker buildx imagetools inspect "$IMAGE_NAME@$digest" --format '{{json .Image}}' > qwen4-config.json
jq --slurpfile config qwen4-config.json '.["image.config"] = $config[0].config' qwen4-image.json > qwen4-receipt.json
python3 "$here/bind_profile.py" qwen4-reference.json qwen4-receipt.json "$CI_COMMIT_SHA" > qwen4.compose.json
