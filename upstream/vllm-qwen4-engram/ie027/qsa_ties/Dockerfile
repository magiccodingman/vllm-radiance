ARG BASE
FROM ${BASE}
RUN --mount=type=bind,source=install.py,target=/tmp/install.py,readonly \
    --mount=type=bind,source=membership.py.inc,target=/tmp/membership.py.inc,readonly \
    PYTHONDONTWRITEBYTECODE=1 python3 /tmp/install.py
