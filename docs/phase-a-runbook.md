# Phase A runbook

One rented machine with two GPUs. Do not run these commands on the laptop. No pod is launched by writing this file.

Still open, do not treat the example as the choice: the exact Qwen 72B FP8 checkpoint. The name `RedHatAI/Qwen2.5-72B-Instruct-FP8-dynamic` below is an example from the plan, not a pin.

## 1. Price

Recheck https://www.runpod.io/pricing the morning of launch. Prefer one Community machine with two H100 PCIe 80 GB GPUs. If that is missing or too expensive for the rule set that morning, use one Community machine with two A100 80 GB GPUs. Not two separate one-GPU machines. Not Secure. Not Lambda.

## 2. Volume and weights

Create a network volume of about 200 GB before the expensive machine. Download weights onto it from a cheaper pod if you can.

- Do not download official Qwen2.5-72B BF16.
- Download a pre-quantized FP8 checkpoint. The example name is `RedHatAI/Qwen2.5-72B-Instruct-FP8-dynamic`. The exact repo is still open. Write the repo you actually use in the day's notes.
- Download `mistralai/Mixtral-8x7B-Instruct-v0.1`. Accept the licence on the cloud machine.
- Put the Hugging Face token on the cloud machine. Do not commit it.

## 3. Launch and alarms

Launch one 2× GPU pod and attach the volume. Set phone alarms for 6 hours and 8 hours. At the top of the day's notes record: instance type, GPU names, `nvidia-smi`, PCIe or SXM, the $/hour you are actually paying, region, and the start time in Asia/Calcutta.

## 4. NCCL on that machine

While weights finish, run `scripts/nccl-intra.sh` on the pod only. Save allreduce and allgather bus bandwidth in GB/s, with message sizes and the command.

## 5. vLLM, Qwen FP8

On the pod only. Confirm the flags that morning. Do not run this on the laptop.

```bash
# ON THE RUNPOD 2x GPU MACHINE ONLY. Do not run on the laptop.
vllm serve EXAMPLE_QWEN_FP8_REPO \
  --tensor-parallel-size 2 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --host 0.0.0.0 --port 8000
```

Replace `EXAMPLE_QWEN_FP8_REPO` with the checkpoint chosen that morning. Run the harness with `harness/configs/phase-a-qwen72b-fp8.yaml` at concurrency 1, 4, and 8. Save JSON under `results/vllm/2xH100/qwen72b-fp8/<date>.json`. Stop vLLM.

## 6. vLLM, Mixtral BF16

On the pod only.

```bash
# ON THE RUNPOD 2x GPU MACHINE ONLY. Do not run on the laptop.
vllm serve mistralai/Mixtral-8x7B-Instruct-v0.1 \
  --tensor-parallel-size 2 \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --host 0.0.0.0 --port 8000
```

Same harness shape. Save `results/vllm/2xH100/mixtral-bf16/<date>.json`. Stop vLLM.

## 7. TensorRT-LLM, time boxed

Build a TP=2 FP8 engine for the Qwen checkpoint first, from the recipe you confirm that morning on the TensorRT-LLM support matrix. If it is still building at the 6-hour alarm, abort and keep vLLM plus NCCL, unless the spend is clearly inside the extra 2–3 hour window. Mixtral in TensorRT-LLM only if the Qwen engine already wrote a results file. Do not leave a build running overnight.

## 8. Copy off and stop

Copy `results/` and the engine logs to the laptop at `/mnt/d/Projects/llm-serving/results`. Stop and terminate the pod in the RunPod dashboard. Closing SSH does not stop billing. Confirm the pod is not billing. Write the dollars actually charged.
