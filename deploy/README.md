# Deploy Config E with CPU KV-cache offloading

This folder starts the same vLLM 0.34.0 server used for the 2 January 2027 offload run: Config E, plus a 160 GiB native CPU KV-cache buffer.

Config E means FP8 KV cache, GPU memory utilization 0.95, prefix caching on, and chunked prefill on. CPU offloading copies KV blocks into host RAM so a later turn can reload them instead of rebuilding the prefix on the GPU.

Do not run these GPU commands on a laptop. Use a machine with two NVIDIA GPUs. Never put `HF_TOKEN` in this repo or in the image.

The YAML keys match vLLM 0.34.0 `vllm serve --config`. Pass `--config` and the path as two arguments.

## Run with Docker Compose

On the GPU machine, from this `deploy/` directory:

```bash
export HF_TOKEN=...   # set in the shell; do not write the value into a committed file
docker compose up --build
```

Compose builds `Dockerfile`, passes `HF_TOKEN` from the host, keeps Hugging Face files in the `huggingface-cache` volume, uses host IPC, publishes port 8000, and reserves 2 NVIDIA GPUs.

Check that the server is up:

```bash
curl -sS http://127.0.0.1:8000/health
```

Stop it with `docker compose down`. The named volume keeps the downloaded weights for the next start.

## Run on RunPod with the official image

Use `vllm/vllm-openai:v0.34.0` on a 2-GPU pod. Put the Hugging Face token in RunPod Secrets and expose it as `HF_TOKEN`. Do not paste the token into the start command, a log, or this repo.

Set the fast download flag, then start the server with the same flags as the YAML:

```bash
export HF_XET_HIGH_PERFORMANCE=1
# HF_TOKEN comes from the RunPod secret, not from a file in git.

vllm serve RedHatAI/Qwen2.5-72B-Instruct-FP8-dynamic \
  --revision 4d9910ef10cf92b072dad8ce7c2a2929fac4fe0f \
  --tensor-parallel-size 2 \
  --max-model-len 8192 \
  --max-num-seqs 256 \
  --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.95 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --kv-offloading-backend native \
  --kv-offloading-size 160 \
  --port 8000
```

If you copied `vllm-config-e-cpu-offload.yaml` onto the pod, this is equivalent:

```bash
vllm serve --config /path/to/vllm-config-e-cpu-offload.yaml
```

`--kv-offloading-size 160` is the total CPU buffer across both tensor-parallel ranks, not 160 GiB per GPU.

## Size `--kv-offloading-size` from container RAM

Size the buffer from the container cgroup RAM limit. Do not use `free -g`. That command reports the whole host.

On the measured pod, `free -g` showed 1511 GiB of host RAM, while the container limit was 401.4 GiB. The offload run used 160 GiB after leaving about 64 GiB of headroom, with bounds 32 to 160 GiB.

Read the cgroup limit inside the container:

```bash
# cgroup v2
cat /sys/fs/cgroup/memory.max

# cgroup v1, used when memory.max is not present
cat /sys/fs/cgroup/memory/memory.limit_in_bytes
```

Convert bytes to GiB by dividing by `1024^3`. Then leave about 64 GiB for the rest of the process, and keep the result inside 32 to 160 GiB unless you have measured a different host. If the cgroup file says `max`, the container is not capped; still leave headroom below the RAM the process is actually allowed to use.

On a new host, change `kv-offloading-size` in the YAML, or pass a new `--kv-offloading-size` on the command line. Command-line flags override the YAML.
