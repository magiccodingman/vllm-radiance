ARG BASE
FROM ${BASE}
RUN --mount=type=bind,source=install.py,target=/tmp/install.py,readonly \
    --mount=type=bind,source=mixed4.py,target=/tmp/mixed4.py,readonly \
    PYTHONDONTWRITEBYTECODE=1 python3 /tmp/install.py
