ARG INTEGRATED_IMAGE
FROM ${INTEGRATED_IMAGE}
# Flatten only the Python changes between the integrated parent and R181.
# No experiment folders, local model paths or host configuration enter the image.
RUN --mount=type=bind,target=/release,readonly \
    set -eu; cd "$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"; \
    sha256sum -c /release/prepared.sha256; \
    patch --batch --forward --fuzz=0 -p1 < /release/runtime.patch; \
    sha256sum -c /release/06c64520c3f4.sha256; \
    awk '{print $2}' /release/06c64520c3f4.sha256 | xargs python3 -m py_compile
LABEL io.radiance.profile="IE-027-R181" \
      io.radiance.reference="sha256:06c64520c3f4ecb6b6729500dc9f28644c714a7ddb518feaf6cf448667cb9f49"
