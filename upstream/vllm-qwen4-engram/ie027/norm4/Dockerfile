ARG BASE
FROM ${BASE}
RUN --mount=type=bind,source=install.py,target=/tmp/install.py,readonly \
    PYTHONDONTWRITEBYTECODE=1 python3 /tmp/install.py
