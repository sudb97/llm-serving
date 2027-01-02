FROM vllm/vllm-openai:v0.34.0

COPY vllm-config-e-cpu-offload.yaml /etc/vllm/vllm-config-e-cpu-offload.yaml

ENV HF_XET_HIGH_PERFORMANCE=1

EXPOSE 8000

# The base image entrypoint is already `vllm serve`. Do not bake HF_TOKEN
# or any other secret into this image.
CMD ["--config", "/etc/vllm/vllm-config-e-cpu-offload.yaml"]
