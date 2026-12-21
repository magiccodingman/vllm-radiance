# Experimental only. Pass a space-separated list of individual PR numbers.
ARG BASE_IMAGE=radiance-helper:pr52-9648aa9d
FROM ${BASE_IMAGE}
USER root
ARG TRIALS
LABEL radiance.experimental.prs="${TRIALS}"
COPY *.patch SHA256SUMS /opt/iqr-trials/
RUN set -eu; test ! -e /dev/kfd; test -n "$TRIALS"; \
    apt-get update && apt-get install -y --no-install-recommends patch; \
    cd /opt/iqr-trials; sha256sum -c SHA256SUMS; \
    cd /opt/vllm/lib/python3.12/site-packages; \
    for pr in $TRIALS; do \
      case "$pr" in 74287|74920|75580|75796) ;; *) exit 1;; esac; \
      patch --batch --forward --fuzz=0 -p1 <"/opt/iqr-trials/$pr.patch"; \
      python -m py_compile $(awk '/^\+\+\+ b\// {print substr($2,3)}' "/opt/iqr-trials/$pr.patch"); \
    done; \
    apt-get purge -y patch; rm -rf /var/lib/apt/lists/*
