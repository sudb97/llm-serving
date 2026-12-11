# Phase A runbook

One rented machine with two GPUs. Do not run these commands on the laptop. No pod is launched by writing this file.

Pinned in M2.0: the Qwen 72B FP8 checkpoint, the images, and the storage. Details are in `results/vllm/2xH100/prep-2026-12-11.md`.

## 1. Price

Recheck https://www.runpod.io/pricing the morning of launch. Use one Secure Cloud machine with two H100 SXM 80 GB GPUs, confirmed 29 Nov 2026 (about $4.39 per GPU-hour, $8.78/hour for the pair, at that check). Not two separate one-GPU machines. Not Lambda.

## 2. Volume and weights

Use the global volume `llm-serving_storage` (ID `cmx1yg2pa000007js9vjm3yc8`). It grows with the data, so there is no size to set. It mounts at `/workspace`. Download weights onto it from a cheaper pod if you can.

Set the container disk to about 150 GB. TensorRT-LLM engines and scratch go there, not on the global volume, because writes there are slower and it has no file locking or atomic rename. The container disk is wiped when the pod stops.

- Do not download official Qwen2.5-72B BF16.
- Download the pinned FP8 checkpoint `RedHatAI/Qwen2.5-72B-Instruct-FP8-dynamic` at revision `4d9910ef10cf92b072dad8ce7c2a2929fac4fe0f` (about 70.1 GiB). Use this same file for vLLM and TensorRT-LLM.
- Download `mistralai/Mixtral-8x7B-Instruct-v0.1` at revision `602298b38fe326f77cfaa480a57cd0494aaf3bfb` (about 87.0 GiB). It is Apache 2.0 and not gated. Safetensors only; skip the `.pt` files.
- For the 7B eval and logprob legs later: `Qwen/Qwen2.5-7B-Instruct` at revision `a09a35458c702b33eeacc393d103063234e8bc28` (about 14.2 GiB) and `RedHatAI/Qwen2.5-7B-Instruct-FP8-dynamic` at revision `a4f1d5442ea284bc8e5a3b3e1a4d528f7d6caacb` (about 8.1 GiB).
- Total for the four checkpoints: about 179.3 GiB.
- Put the Hugging Face token on the cloud machine as a RunPod secret only. Do not commit it.

## 3. Launch and alarms

Launch one 2× H100 SXM pod and attach the global volume.

Images:

- vLLM: `vllm/vllm-openai:v0.34.0`. It needs CUDA 13. Run `nvidia-smi` first; if the driver is too old, use `vllm/vllm-openai:v0.32.0-cu129`.
- TensorRT-LLM: `nvcr.io/nvidia/tensorrt-llm/release:1.3.0`. An anonymous pull worked when checked. If RunPod cannot pull it, add registry auth for `nvcr.io` with username `$oauthtoken` and an NGC key.

Set phone alarms for 6 hours, 8 hours, and 11 hours. At the top of the day's notes record: instance type, GPU names, `nvidia-smi`, PCIe or SXM, the $/hour you are actually paying, region, and the start time in Asia/Calcutta.

## 4. NCCL on that machine

While weights finish, run `scripts/nccl-intra.sh` on the pod only. Save allreduce and allgather bus bandwidth in GB/s, with message sizes and the command.

## 5. vLLM, Qwen FP8

On the pod only. Confirm the flags that morning. Do not run this on the laptop.

```bash
# ON THE RUNPOD 2x GPU MACHINE ONLY. Do not run on the laptop.
vllm serve /workspace/RedHatAI/Qwen2.5-72B-Instruct-FP8-dynamic \
  --tensor-parallel-size 2 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --host 0.0.0.0 --port 8000
```

The model path assumes the checkpoint was downloaded into `/workspace` on the global volume. If it landed elsewhere, use that path or the pinned repo ID with `--revision 4d9910ef10cf92b072dad8ce7c2a2929fac4fe0f`. Run the harness with `harness/configs/phase-a-qwen72b-fp8.yaml` at concurrency 1, 4, and 8. Save JSON under `results/vllm/2xH100/qwen72b-fp8/<date>.json`. Stop vLLM.

## 6. vLLM, Mixtral BF16

On the pod only.

```bash
# ON THE RUNPOD 2x GPU MACHINE ONLY. Do not run on the laptop.
vllm serve mistralai/Mixtral-8x7B-Instruct-v0.1 \
  --revision 602298b38fe326f77cfaa480a57cd0494aaf3bfb \
  --tensor-parallel-size 2 \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --host 0.0.0.0 --port 8000
```

Same harness shape. Save `results/vllm/2xH100/mixtral-bf16/<date>.json`. Stop vLLM.

## 7. TensorRT-LLM, time boxed

Use the same pinned Qwen FP8 checkpoint as vLLM, TP=2. The TensorRT-LLM PyTorch backend can load that Hugging Face FP8 file directly, without an engine build. If you do build an engine, confirm the recipe that morning on the TensorRT-LLM support matrix and keep the engine on the container disk (about 70–75 GB). If the file will not load, write the abort note; do not download official 72B BF16 instead. If it is still building at the 6-hour alarm, abort and keep vLLM plus NCCL, unless the spend is clearly inside the extra 2–3 hour window. Mixtral in TensorRT-LLM only if the Qwen engine already wrote a results file. Do not leave a build running overnight.

## 8. Copy off and stop

Copy `results/` and the engine logs to the laptop at `/mnt/d/Projects/llm-serving/results`. Stop and terminate the pod in the RunPod dashboard. Closing SSH does not stop billing. Confirm the pod is not billing. Write the dollars actually charged.
