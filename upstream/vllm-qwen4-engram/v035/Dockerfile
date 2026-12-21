ARG HELPER_IMAGE
ARG PATCH_IMAGE=radiance-local:helper-patch-d08e2271326f
FROM ${PATCH_IMAGE} AS patchtool
FROM ${HELPER_IMAGE}
RUN --mount=type=bind,from=patchtool,source=/usr/bin/patch,target=/usr/bin/patch,ro --mount=type=bind,target=/port,readonly bash /port/v035/apply.sh
LABEL io.radiance.experiment="IE027-on-v035"
