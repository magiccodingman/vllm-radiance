FROM radiance-local:ie026-certified-prefill-0oxbjr2z
LABEL org.opencontainers.image.revision="1da3531257976be8fbb64c5b18c9347950de6e70"
COPY radiance_certified_prefill.py /usr/local/lib/python3.14/dist-packages/vllm/radiance_certified_prefill.py
RUN python3 -m py_compile /usr/local/lib/python3.14/dist-packages/vllm/radiance_certified_prefill.py
