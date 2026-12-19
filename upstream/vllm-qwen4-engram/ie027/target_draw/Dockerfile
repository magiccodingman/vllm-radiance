ARG BASE
FROM ${BASE}
RUN --mount=type=bind,source=install.py,target=/tmp/install.py,readonly \
    --mount=type=bind,source=target_draw.py,target=/tmp/target_draw.py,readonly \
    PYTHONDONTWRITEBYTECODE=1 python3 /tmp/install.py
