# Multi-GPU LLM Serving — working plan (M0–M4)

This is the working plan for Sudarshan’s personal serving project. Hand this file to a Cursor coding agent and complete **one block at a time**, in order, from M0 to M4. M5 is optional and is not part of the core.

Canonical plan page: [Multi-GPU LLM Serving: 4-week UAE portfolio plan](https://cursor.com/canvas/store-7aa16e2a-e006-4753-8da5-c9f89f80c165/11e67e63-3ddd-43b1-9def-f38f00c2b72a). If this file and the Page disagree on a number, trust a results file you actually saved; otherwise follow this file.

**Interviews come first.** Google first rounds are 17 November 2026, 3:30 PM IST, and 20 November 2026, 3:00 PM IST. Week 1 (16–20 November) is light, unpaid, and laptop-only. Do not rent a GPU until both interviews are done and M0 plus M1 are finished.

---

## If you are a Cursor coding agent

1. Read this whole file once. Then do only the next unfinished block.
2. Create and edit files only under `D:\Projects\llm-serving` (`/mnt/d/Projects/llm-serving` in WSL). Never write project files, caches, Docker images, models, or WSL disks on `C:`.
3. Never pull vLLM or TensorRT-LLM GPU images on this laptop. Never load a 7B or larger model locally. The GTX 1650 (4 GB) is not used for models.
4. Never invent benchmark numbers. Never fill a CV placeholder. If a step needs a paid cloud machine, stop and wait for Sudarshan to approve the launch.
5. When a block is done, save the artifact listed in that block, then stop and wait for the next block.
6. Keep commands and comments in plain language. You may not have used these tools before — that is expected.

---

## Rules that always apply

### Honesty

- A tool is not experience until the file is in the repo and the number comes from your run.
- Fill every `[placeholder]` in a CV bullet only after the matching file exists under `results/`.
- If TensorRT-LLM does not finish, keep only the vLLM sentence. If you skip Triton or M5, omit those bullets.
- Laptop kind and Slurm-in-Docker are dry runs. They do not replace Phase B. After Phase B, the resume must still say this was a personal two-VM setup, not a production cluster.
- Do not restate Netradyne TensorRT numbers, the older L4 FP8 kernel numbers, or the Arm NEON GEMM as results of this project. Keep this repo separate from those projects.

### Cost safety

- Prepare every command, Dockerfile, manifest, and the harness on the laptop before you pay for anything.
- Recheck the provider price page on the morning you launch. Rates move.
- Phase A: rent **one** machine that already has two GPUs. Two separate one-GPU machines will not do.
- Phase A: use RunPod **Secure Cloud**, 2× H100 SXM 80GB (confirmed 29 Nov 2026). Community Cloud is out because its stock is unreliable. Not Lambda. Updated 2026-12-11.
- Phase B: use two 1× L4 VMs on-demand, not A40, unless an L4 has already failed to fit 7B. Do not buy an E2E committed term.
- Set a phone alarm at **6 hours** and at **8 hours** in every paid session.
- Stop the machine the moment results are copied off. RunPod bills per second; E2E bills per minute. Closing the SSH window does not stop billing.
- Do not debug on an H100. Do not leave a TensorRT-LLM build running overnight. No third paid session. Hard ceiling is $100.

### Laptop and disk (D: only)

This is a Windows 11 Home laptop: i7-9750H (6 cores), 24 GB RAM, GTX 1650 with 4 GB (unused for models), WSL2, and Docker Desktop. **C: has only about 15 GB free. Nothing large goes there.**

| What | Where it must live |
| --- | --- |
| Git repo | `D:\Projects\llm-serving` → `/mnt/d/Projects/llm-serving` in WSL |
| Docker Desktop disk image | `D:\DockerData` |
| Ubuntu WSL distro (the `.vhdx`) | under `D:\WSL\` (or another folder on `D:`) |
| WSL swap file | `D:\WSL\swap.vhdx` |
| Pip / Hugging Face / any caches | `/mnt/d/caches/...` |
| Binaries you install (`kind`, `kubectl`) | `/mnt/d/Projects/llm-serving/bin` |

The only exception is `.wslconfig`, which Windows requires at `C:\Users\<You>\.wslconfig`. That file is a few hundred bytes. After you create or change it, run `wsl --shutdown` from PowerShell, then reopen Ubuntu.

Use this `.wslconfig`:

```ini
[wsl2]
memory=10GB
processors=4
swap=4GB
swapFile=D:\\WSL\\swap.vhdx
localhostForwarding=true
```

That caps WSL at about 10 GB of RAM so Windows does not get squeezed. Because memory is tight, **do not run kind and the Slurm Docker stack at the same time**. Tear one down before you start the other.

Before any Docker pull or build, source the path file you will create at `/mnt/d/Projects/llm-serving/env/wsl-d-drive.sh` so caches stay on `D:`.

Never pull these images on the laptop (they are huge and are only for the cloud machines):

- any `vllm/vllm-openai` or other vLLM GPU image
- any TensorRT-LLM or `nvcr.io/nvidia/tensorrt*` image
- any large `nvidia/cuda` devel image
- official Triton server images, unless you are doing the optional M1 Triton block **and** `D:` still has plenty of free space (those images can be many GB). Prefer skipping Triton if space is tight.

Local tests use a small CPU-only stand-in server, or at most a tiny CPU model that is a few tens of MB, never 7B or 72B.

---

## 1. Short project summary

You will build a personal project that serves large language models — programs that generate text — in the same style used in data centres.

Most of the hours are free work on the laptop: you package the code so it runs the same way on any machine, practise the cluster files, and finish a test program (the **harness**) before you pay for anything.

There are two short paid phases:

- **Phase A (RunPod):** one machine with two industry-standard NVIDIA H100 GPUs (80 GB each). You split two large models across those two cards with tensor parallelism (TP=2), compare vLLM and TensorRT-LLM, and measure intra-node NCCL (the two GPUs talking inside one machine).
- **Phase B (E2E Networks):** two full Linux virtual machines with root (TIR/Cloud GPU VMs, not container jobs), each with one L4 (or A40 if an L4 has failed). You install k3s and the NVIDIA device plugin, deploy vLLM serving Qwen2.5-7B-Instruct, install Slurm across both nodes, and compare multi-node NCCL over ordinary Ethernet with the Phase A intra-node figure.

Five extra workstreams, approved on 18 November 2026, sit on top of those two phases. They are a small personal version of the Representative Projects on [Anthropic’s Performance Engineer, Inference Systems posting](https://job-boards.greenhouse.io/anthropic/jobs/5224564008) (read 18 November 2026, Asia/Calcutta): a latency-gap trace, a correctness eval gate, a FLOPs/roofline notebook, a cross-platform numerical check, and a latency–cost model that can drive a small autoscaler. This plan does not claim Anthropic experience or production-fleet work.

Those measured numbers — time to first word, time per later word, words per second, and dollars per million words, plus the five workstream artifacts — are what can later go on the CV. Nothing goes on the CV until the matching `results/` file exists.

---

## 2. Goals and metrics

This project covers three gaps from the 10 November 2026 UAE job scout: work on more than one GPU, experience with serving tools and cluster software, and talking about the work as speed and cost at scale.

You have not used vLLM, TensorRT-LLM, Triton, NCCL, Kubernetes, Slurm, or Docker at work. All seven stay in the plan. vLLM, TensorRT-LLM, and NCCL get full GPU measurements in Phase A. Kubernetes and Slurm get a free laptop dry run, then real two-machine work in Phase B. Triton is optional.

**Metrics the harness must record** (same questions, same concurrency, same output shape for every server):

| Metric | What it means |
| --- | --- |
| TTFT | Time to first token: how long until the first word-piece appears, in ms |
| TPOT | Time per output token: how long each later word-piece takes, in ms |
| p50 / p99 | Median, and the time that 99% of requests are faster than |
| Throughput (tok/s) | Word-pieces produced per second, across all requests |
| Memory used | GPU memory if the server reports it; otherwise “not reported” |
| $/1M tokens | Cost to produce one million word-pieces, using the rental rate you actually paid that day |
| Concurrency, context length, model, GPU, date, command line | Always stored next to the numbers |

The harness talks to an **OpenAI-compatible HTTP endpoint** (usually `POST /v1/chat/completions`) so the same client can hit the CPU stand-in, vLLM, and TensorRT-LLM. Use streaming responses so TTFT and TPOT can be measured honestly. Where the server exposes it, also record **queue wait** (how long a request sat before work started) and scrape vLLM’s `/metrics` page (Prometheus format; confirm the exact metric names on the version you install).

The correctness gate, roofline notebook, logprob comparison, and autoscaling sweep have their own artifacts, described in the workstream blocks under M1–M4. Write pass/fail thresholds and logprob tolerances **before** you look at GPU results.

---

## 3. Hardware and models

### Phase A — RunPod, one 2× GPU machine

- **Confirmed (Updated 2026-12-11):** 2× H100 SXM 80GB, RunPod Secure Cloud, $4.39 per GPU-hour ($8.78/hour for the pair). Price read 29 November 2026; recheck [runpod.io/pricing](https://www.runpod.io/pricing) before launch. The earlier plan said 2× H100 PCIe on Community at about $3.98/hour for the pair.
- **Fallback:** the old 2× A100 80GB Community fallback is no longer valid, because Community Cloud is out. No Secure Cloud A100 fallback has been confirmed.
- **Not in budget:** Lambda 2× H100 SXM (about $76 for 8 hours before Phase B).
- H100 SXM is now the chosen board (Secure Cloud), not an optional upgrade. Updated 2026-12-11.

**Main model:** Qwen2.5-72B-Instruct in **FP8**, TP=2. Official Qwen weights are BF16 and are about 135.4 GB — they will not leave useful KV-cache room on 2×80GB, and you must **not** load them on the rented machine to quantize in place. Use a pre-quantized FP8 checkpoint. **Pinned (Updated 2026-12-11):** `RedHatAI/Qwen2.5-72B-Instruct-FP8-dynamic` at revision `4d9910ef10cf92b072dad8ce7c2a2929fac4fe0f`, used by both vLLM and TensorRT-LLM. See `results/vllm/2xH100/prep-2026-12-11.md`. That is not the official Qwen file. Plan an 8,000-token context, not the full 128,000.

**Second model:** Mixtral 8x7B Instruct in **BF16**, TP=2, official `mistralai/Mixtral-8x7B-Instruct-v0.1`, pinned at revision `602298b38fe326f77cfaa480a57cd0494aaf3bfb` (Updated 2026-12-11: Apache 2.0 and not gated, so there is no licence to accept; safetensors only). Mixtral is a mixture-of-experts model: eight expert networks, two used per word, but all ~46.7B parameters still sit in memory. BF16 weights are about 93.4 GB, which fits on 2×80GB and does not fit on one 80GB card. Mixtral FP8 would fit on a single 80GB card, so it is not the two-GPU story; you may try it only if time remains.

vLLM supports both models with `--tensor-parallel-size 2`. TensorRT-LLM lists Mixtral explicitly and supports the Qwen2 architecture that Qwen2.5-72B uses; confirm the build recipe on the day, and time-box it. Build Qwen first. Mixtral in TensorRT-LLM is extra.

Also measure **intra-node NCCL** (allreduce and allgather) on those same two GPUs.

After the core bake-off files are saved, use about **2 to 3 extra hours on the same 2× H100 machine** for the latency-gap trace (including a short Nsight Systems profile), the H100 side of the correctness gate, and greedy logprobs of Qwen2.5-7B for the later cross-platform check. Do not start that extra work until Qwen 72B vLLM and NCCL results are already on disk. Qwen2.5-72B in FP8 will not fit at TP=1, so the TP1 vs TP2 and FP8 vs BF16 legs of the eval gate use the **7B** model.

### Phase B — E2E Networks, two full VMs

- Two machines you can SSH into as **root**, with a normal Linux system and systemd. Not a TIR container job, not a managed endpoint. If a TIR Instance is container-backed and has no systemd or root, launch E2E Cloud GPU VMs instead. Nested Kubernetes inside a container is not the plan.
- **Recommended:** one L4 (24 GB) on each VM, ₹49/hour ex-tax, checked 15 November 2026 on [e2enetworks.com/gpu-cloud](https://www.e2enetworks.com/gpu-cloud).
- **A40** is ₹96/hour ex-tax (verified the same day). Use it only if L4 is too tight. 7B does not need 48 GB.
- **Model:** Qwen2.5-7B-Instruct (or Mistral-7B-Instruct). About 14–16 GB in BF16, so it fits on one L4 with a modest batch. It does **not** need two machines for memory. The two machines are for k3s, Slurm, Ethernet NCCL, the L4 side of the numerical-divergence check, and a small latency–cost plus autoscaling demo. Two L4s can run at most two 7B replicas (one GPU each). That is enough to show scale from 1 to 2 copies, not a production fleet.
- Install **k3s** plus the **NVIDIA device plugin**, deploy vLLM 7B as a Deployment and a Service, install **Slurm on both nodes**, submit the benchmark and NCCL tests with `sbatch`, and run **multi-node NCCL over ordinary Ethernet**. Ethernet will look much slower than Phase A intra-node NCCL; that difference is the result, not a failure. In the same Phase B window, sweep `max-num-seqs` and concurrency, plot p99 latency against cost per million tokens, pick the knee, and try to scale replicas with KEDA or an HPA custom metric from vLLM’s waiting-request signal.

A prepaid E2E wallet must already hold about **24 hours of credit per machine** before launch. That is a balance check, not a 24-hour charge. For two L4s you need about ₹2,352 of infra credits in the wallet (2 × 49 × 24). You are billed by the minute while the VMs run. GST is added when you buy credits. GPU instances include 200 GB of workspace free, which is enough for 7B.

---

## 4. Budget

Prices below were read on 15 November 2026 (Asia/Calcutta). Rupee conversions use about ₹94.24 per US dollar that day. Recheck before you launch.

The five added workstreams need about **2 to 3 extra hours on the 2× H100 pair** after the core bake-off. At $4.39 per GPU-hour that is 2 × $4.39 × 2 to 3 hours = **about $18 to $26** (Updated 2026-12-11; it was about $8 to $12 at the old rate). The roofline notebook uses numbers you already measured, so it adds no GPU time. The eval scripts, divergence script, and autoscaling files are written on the laptop. The L4 divergence run and the latency–cost sweep fit inside the existing Phase B window if you time-box them. The hard ceiling stays **$100**.

| Item | Planned hours and rate | Cost |
| --- | --- | --- |
| M0 + M1 laptop work (including new scripts and notebook skeleton) | 0 GPU hours | $0 |
| Phase A core bake-off | 2× H100 SXM Secure × 8 hours × $8.78/hour | $70.24 (about ₹6,619) |
| Phase A extra: latency trace, 7B eval, H100 logprobs | 2× H100 SXM Secure × 2–3 hours × $8.78/hour | about $18–26 (about ₹1,655–2,482) |
| Phase A global volume `llm-serving_storage` for weights (delete when done) | ~180 GiB stored; first 100 GB free, then $0.09/GB-month, plus request fees | about $7/month |
| Phase B recommended (includes divergence + sweep + autoscaling, time-boxed) | 2 × L4 × 8 hours × ₹49/hour, ex-tax | ₹784 (about $8.32), plus GST |
| M4 write-up and roofline notebook | laptop only, no extra GPU | $0 |
| **Planned GPU + disk (10–11 H100-pair hours + 8 hours on two L4s)** | | **about $103–112** |
| **Target with buffer and GST** | failed start, leftover L4 time, tax | **above $100 at these hours** |
| **Hard ceiling** | no third session, no 16-bit Qwen 72B, no A40 unless L4 failed | **$100** |

A100 fallback for Phase A: no longer valid (Updated 2026-12-11), because it assumed Community Cloud. The budget rows above were recalculated at $8.78/hour for the pair; at the planned 10–11 H100-pair hours, Phase A alone is about $88–97, so the planned hours no longer fit under the $100 ceiling once Phase B is added. The hours themselves are not changed here.

Core time is still about 55–60 hours over 4 weeks (6–8 in week 1, then about 12–15 in each of weeks 2–4). The extra workstreams fit in that window: scripts in week 2, 2–3 H100-pair hours at the end of week 3, Phase B extras in week 4, roofline in the M4 write-up. Optional M5 adds 12–15 hours.

---

## 5. Timeline

The calendar stays **4 to 5 weeks**. The new workstreams are folded into M1–M4 rather than adding a sixth week.

| When | Milestone | Hours | Spend | New workstreams in this week |
| --- | --- | --- | --- | --- |
| Week 1 — 16–20 Nov 2026 | M0 laptop setup. Interviews on 17 and 20 Nov come first. | 6–8 | $0 | None. Interviews first. |
| Week 2 — 21–27 Nov | M1 finish harness, runbooks, eval/divergence/roofline scripts, KEDA manifests, optional Triton | 12–15 | $0 | Write all five scripts and the written thresholds. No GPU. |
| Week 3 — 28 Nov – 4 Dec | M2 Phase A: 8-hour core bake-off, then 2–3 extra H100-pair hours | 12–15 including the session | ~$88–97 + storage (Updated 2026-12-11) | Latency-gap trace (1). H100 legs of the eval gate (2) and logprobs for divergence (4). |
| Week 4 — 5–11 Dec | M3 Phase B, then M4 write-up and roofline notebook | 12–15 including the session | ~₹784 + GST | L4 leg of divergence (4). Latency–cost sweep and KEDA/HPA (5). Fill the roofline notebook from saved numbers (3), no extra GPU. |
| Optional, 12–18 Dec | M5 FP8 kernel, only if energy and budget remain | 12–15 | only if still inside the target | Not required for the five workstreams. |

**Where each workstream lands:** (1) Latency gap trace — scripts in M1, run in M2 after the bake-off. (2) Correctness eval gate — threshold and script in M1, H100 configs in M2, remaining 7B configs in M3 if needed. (3) FLOPs/roofline funnel — notebook skeleton in M1, filled in M4 from existing results, no extra GPU time. (4) Cross-platform divergence — script in M1, H100 7B logprobs in M2, L4/A40 logprobs in M3. (5) Latency–cost model and autoscaling — manifests and sweep script in M1, run in M3 on k3s.

**3-week cut:** keep M0, M1, M2, and a short M4 write-up. Defer M3 (Phase B) and M5. Without Phase B, Kubernetes, Slurm, workstream 5, and the L4 side of workstream 4 stay undone, and the CV must say so. You can still finish workstream 3 (roofline) and the H100 side of workstreams 1–2 and 4. Cut Mixtral in TensorRT-LLM. If the TensorRT-LLM engine is still building late in the Phase A core window, stop, keep vLLM + NCCL, and only use the extra 2–3 hours for the trace and 7B logprobs if the core files are already saved and you are still inside the target.

---

## 6. Repo layout

Create this tree under `/mnt/d/Projects/llm-serving`. Do not invent a second repo.

```
/mnt/d/Projects/llm-serving/                 # D:\Projects\llm-serving
  README.md
  plan.md                           # copy of this file
  .gitignore
  env/
    wsl-d-drive.sh                  # exports caches onto D:
  bin/                              # kind, kubectl, and other tools
  docs/
    metrics.md                      # exact metric definitions
    phase-a-runbook.md              # commands to paste on RunPod
    phase-b-runbook.md              # commands to paste on the E2E VMs
    eval-gate-threshold.md          # PASS/FAIL rules, written before any GPU scores
    divergence-tolerance.md         # logprob / first-token rules, also written first
    workstreams-anthropic.md        # short map to the Anthropic representative projects
  docker/
    Dockerfile.harness              # slim Python, no GPU
    Dockerfile.standin              # CPU OpenAI-compatible stand-in
    compose.yaml                    # stand-in + harness on the laptop
    compose.slurm.yaml              # local Slurm dry run
    slurm/                          # slurmctld + two slurmd Docker bits
  harness/
    requirements.txt
    src/harness/                    # the test program
    prompts/default.jsonl
    configs/local-standin.yaml
    configs/phase-a-qwen72b-fp8.yaml
    configs/phase-a-mixtral-bf16.yaml
    configs/phase-b-qwen7b.yaml
  k8s/
    kind-config.yaml
    standin-deployment.yaml         # for the local kind dry run
    standin-service.yaml
    vllm-7b-deployment.yaml         # Phase B only; do not apply locally
    vllm-7b-service.yaml
    prometheus.yaml                 # scrape vLLM /metrics on k3s; Phase B only
    keda-scaledobject.yaml          # or hpa.yaml; Phase B only, do not apply locally
  slurm/
    job-hello.sh                    # local dry-run job
    job-bench.sh                    # Phase B benchmark
    job-nccl.sh                     # Phase B multi-node NCCL
  eval/
    prompts/fixed.jsonl             # fixed correctness prompts
    gsm8k_subset.json               # small fixed GSM8K slice (for example 50 items)
    run_gate.py                     # prints PASS or FAIL and writes a report
  notebooks/
    roofline.ipynb                  # formulas in M1; numbers filled in M4
  scripts/
    check-disk.sh
    save-docker-artifacts.sh
    nccl-intra.sh                   # run on the 2× GPU machine only
    nccl-multinode.sh               # run on the two E2E VMs only
    latency_trace.py                # join harness timings with /metrics; on GPU machines only
    nsys-short.sh                   # short Nsight Systems capture; cloud only
    divergence.py                   # greedy logprobs, first divergent token
    cost_sweep.py                   # max-num-seqs and concurrency sweep
  results/
    docker/
    k8s/local/
    k8s/e2e/
    slurm/local/
    slurm/e2e/
    vllm/2xH100/qwen72b-fp8/
    vllm/2xH100/mixtral-bf16/
    vllm/e2e-7b/
    trtllm/2xH100/qwen72b-fp8/
    nccl/2xH100/
    nccl/e2e-multinode/
    triton/local/
    plugin/
    trace/2xH100/
    eval-gate/
    roofline/
    divergence/
    autoscale/e2e/
  artifacts/docker/
  cv/bullets.md                     # placeholders only, until M4
```

`.gitignore` should ignore caches, `__pycache__`, `.venv`, large weight files, and any accidental `.vhdx`. Track `results/**/*.json` and `results/**/*.md`.

---

## Five added workstreams (Anthropic-inspired)

These five items were added with Sudarshan’s approval on 18 November 2026. They follow the themes of the Representative Projects on Anthropic’s Performance Engineer, Inference Systems job posting ([Greenhouse 5224564008](https://job-boards.greenhouse.io/anthropic/jobs/5224564008), read 18 November 2026): tracing a latency gap down to a scheduling or kernel cause, a trusted correctness eval gate, a FLOPs funnel against a roofline, a cross-platform numerical divergence with an acceptance threshold, and a latency–cost model that feeds an autoscaler. Your versions are short, personal, and small-scale. Do not describe them as production-fleet work or as work done at Anthropic.

The detailed blocks (why, steps, done-when, artifact) are folded into M1–M4 below. A short map:

| Workstream | Why, in one line | Where you write it | Where you run it | Artifact folder |
| --- | --- | --- | --- | --- |
| 1. Latency gap trace | Explain the vLLM vs TensorRT-LLM gap in milliseconds, not just as a single tok/s number | M1 (script) | M2, after both serves, on 2× H100 | `results/trace/2xH100/` |
| 2. Correctness eval gate | Catch real output changes versus run-to-run noise, with a written PASS/FAIL rule | M1 (prompts, threshold, script) | M2 on H100; leftover 7B configs in M3 | `results/eval-gate/` |
| 3. FLOPs/roofline funnel | Show how close prefill and decode came to the H100’s theoretical limits | M1 (notebook skeleton) | M4, no extra GPU, using saved timings | `results/roofline/` |
| 4. Cross-platform numerical divergence | Find the first token where H100 and L4/A40 disagree, and whether the attention backend is the cause | M1 (script + tolerance) | M2 (H100 7B logprobs), M3 (L4/A40) | `results/divergence/` |
| 5. Latency–cost model and autoscaling | Pick a knee on p99 vs $/1M tokens, then scale 1→2 replicas from a waiting-request metric | M1 (sweep script, KEDA/HPA YAML) | M3 on k3s | `results/autoscale/e2e/` |

---

## M0 — Laptop setup (Week 1, 6–8 hours, $0)

Goal of M0: the repo exists on `D:`, Docker is proven with a small image, kind and Slurm have been practised locally, and no GPU image or paid machine has been touched. Interviews on 17 and 20 November come first — if a day is an interview day, only do light work or skip it.

### M0.1 — Put WSL, Docker, and caches on D:

**Goal.** Confirm the Ubuntu distro, Docker’s disk, and swap live on `D:`. Cap WSL at 10 GB RAM. Make sure `C:` is not being used.

**Steps.**

1. In **PowerShell**, check free space. You want plenty of free space on `D:`, and you do not want to write to `C:`:

```powershell
Get-PSDrive C,D | Format-Table Name, @{N='UsedGB';E={[math]::Round($_.Used/1GB,1)}}, @{N='FreeGB';E={[math]::Round($_.Free/1GB,1)}}
```

2. Create the folders on `D:` if they do not exist:

```powershell
New-Item -ItemType Directory -Force -Path D:\Projects\llm-serving, D:\DockerData, D:\WSL, D:\caches
```

3. Create or edit `C:\Users\<You>\.wslconfig` with the 10 GB memory cap and `swapFile=D:\\WSL\\swap.vhdx` shown above. Then:

```powershell
wsl --shutdown
```

Reopen Ubuntu and confirm the cap is in effect:

```bash
free -h
```

Memory should be about 10 GB, not 24 GB.

4. Confirm the Ubuntu VHDX is already on `D:`. In PowerShell:

```powershell
Get-ChildItem HKCU:\Software\Microsoft\Windows\CurrentVersion\Lxss | ForEach-Object {
  Get-ItemProperty $_.PSPath | Select-Object DistributionName, BasePath
}
```

If `BasePath` is already under `D:\`, skip the move. If it is still on `C:`, **back up first**, then move it (this unregisters the distro; only do it if Sudarshan confirms):

```powershell
wsl --shutdown
wsl --export Ubuntu D:\WSL\ubuntu-backup.tar
wsl --unregister Ubuntu
wsl --import Ubuntu D:\WSL\Ubuntu D:\WSL\ubuntu-backup.tar --version 2
```

Then set the default user if needed (`ubuntu.exe config --default-user <you>` or the equivalent for your distro name).

5. Move Docker Desktop’s disk image to `D:\DockerData` if it is not already there: Docker Desktop → Settings → Resources → Advanced → Disk image location → `D:\DockerData`. Apply and wait for the restart. In WSL:

```bash
docker info | grep -i "Docker Root Dir"
```

6. After the repo exists (next block), you will source `env/wsl-d-drive.sh`. For now, also check that `/mnt/d` is writable:

```bash
df -h /mnt/d /mnt/c
touch /mnt/d/Projects/llm-serving/.write-test && rm /mnt/d/Projects/llm-serving/.write-test
```

**Files to create.** `C:\Users\<You>\.wslconfig` (tiny, required location). Folders `D:\Projects\llm-serving`, `D:\DockerData`, `D:\WSL`, `D:\caches`.

**Done when.** `free -h` shows about 10 GB; Docker Desktop’s disk image is on `D:`; the Ubuntu VHDX path is on `D:`; `df -h /mnt/d` works; `C:` free space has not dropped by gigabytes.

**Artifact.** `results/docker/<YYYY-MM-DD>/m0-disk-check.md` — paste the `Get-PSDrive` output, `free -h`, the Lxss `BasePath`, and `docker info` root dir. Create this file after M0.2 if the `results/` folder does not exist yet.

---

### M0.2 — Create the repo on D:

**Goal.** An empty, well-structured git repo exists at `/mnt/d/Projects/llm-serving`, with path safeguards and this plan copied in.

**Steps.**

1. In WSL:

```bash
mkdir -p /mnt/d/Projects/llm-serving
cd /mnt/d/Projects/llm-serving
git init
```

2. Create the directory tree listed in section 6 (including the empty `results/` and `artifacts/` folders). Copy this plan into `plan.md` in the repo.

3. Write `env/wsl-d-drive.sh`:

```bash
# Source from /mnt/d/Projects/llm-serving:  source env/wsl-d-drive.sh
export LLM_SERVING_ROOT=/mnt/d/Projects/llm-serving
export PATH="$LLM_SERVING_ROOT/bin:$PATH"
export PIP_CACHE_DIR=/mnt/d/caches/pip
export XDG_CACHE_HOME=/mnt/d/caches/xdg
export HF_HOME=/mnt/d/caches/hf
export HUGGINGFACE_HUB_CACHE=/mnt/d/caches/hf
export TMPDIR=/mnt/d/caches/tmp
export TMP=/mnt/d/caches/tmp
export TEMP=/mnt/d/caches/tmp
mkdir -p "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$HF_HOME" "$TMPDIR" "$LLM_SERVING_ROOT/bin"
cd "$LLM_SERVING_ROOT"
```

Add `source /mnt/d/Projects/llm-serving/env/wsl-d-drive.sh` to `~/.bashrc` only if that bashrc lives in the WSL distro on `D:` (it does, once the VHDX is on `D:`).

4. Write `scripts/check-disk.sh` that prints `df -h /mnt/d /mnt/c`, `docker system df`, and `free -h`, and exits non-zero if `/mnt/c` is under 10 GB free or `/mnt/d` is under 20 GB free (adjust the threshold if `D:` is smaller, but never ignore a full `C:`).

5. Write a short `README.md` that states the project goal, the two phases, “no invented numbers”, and “do not pull vLLM/TensorRT-LLM images on this laptop”.

6. Write `cv/bullets.md` with the placeholder templates from section 12, untouched.

7. Commit on `D:`:

```bash
source /mnt/d/Projects/llm-serving/env/wsl-d-drive.sh
bash scripts/check-disk.sh
git add -A
git commit -m "M0: repo scaffold on D: drive"
```

**Files to create.** The tree in section 6, `env/wsl-d-drive.sh`, `scripts/check-disk.sh`, `README.md`, `.gitignore`, `cv/bullets.md`, `plan.md`.

**Done when.** `pwd` is `/mnt/d/Projects/llm-serving`, `git log` shows the first commit, and `bash scripts/check-disk.sh` passes.

**Artifact.** The git commit itself, plus `results/docker/<date>/m0-disk-check.md` if you still owe it from M0.1.

---

### M0.3 — CPU stand-in server, harness skeleton, and Docker

**Goal.** A small CPU-only stand-in implements an OpenAI-compatible chat endpoint. A slim harness image can hit `/health` and one chat request. No GPU images are pulled.

**Steps.**

1. Source the env file. Run `bash scripts/check-disk.sh`.

2. Write `docker/Dockerfile.standin` and `docker/Dockerfile.harness` on top of `python:3.12-slim` only. Do not use CUDA or vLLM bases.

3. Write a small stand-in app (FastAPI or Flask) that listens on port 8000 and provides:

   - `GET /health` → `{"status":"ok"}`
   - `GET /v1/models`
   - `POST /v1/chat/completions` with non-streaming and **streaming** (`text/event-stream`) replies
   - A fixed, small delay before the first chunk (so TTFT is measurable) and a fixed delay between later chunks (so TPOT is measurable)
   - A `model` name in the response, for example `standin-cpu`

   Do not download a language model for this stand-in. Fake tokens are enough.

4. Write a harness skeleton that:

   - Reads a base URL, model name, concurrency, and a prompt file
   - Sends `POST /v1/chat/completions` with `stream=true`
   - Records TTFT, per-token times, totals, and errors
   - Writes a JSON file to a path you pass on the command line

   It does not need p50/p99 or $/1M tokens yet (those are M1). It does need a working streaming request and a JSON dump.

5. Write `docker/compose.yaml` that starts the stand-in and, optionally, a one-shot harness container on the same Docker network. Bind-mount `/mnt/d/Projects/llm-serving` so results land on `D:`.

6. Build and run (this should pull only `python:3.12-slim`):

```bash
source /mnt/d/Projects/llm-serving/env/wsl-d-drive.sh
bash scripts/check-disk.sh
cd /mnt/d/Projects/llm-serving
docker compose -f docker/compose.yaml build
docker compose -f docker/compose.yaml up --abort-on-container-exit
```

7. Save image IDs and a health-check log:

```bash
mkdir -p artifacts/docker/$(date +%F)
docker images --digests > artifacts/docker/$(date +%F)/images.txt
docker compose -f docker/compose.yaml logs > artifacts/docker/$(date +%F)/compose.log
# keep a copy under results too
mkdir -p results/docker/$(date +%F)
cp -r artifacts/docker/$(date +%F)/. results/docker/$(date +%F)/
```

8. Write `scripts/save-docker-artifacts.sh` so you can repeat step 7 in one command.

**Files to create.** `docker/Dockerfile.standin`, `docker/Dockerfile.harness`, `docker/compose.yaml`, stand-in source, harness skeleton, `harness/prompts/default.jsonl` (a handful of short prompts), `scripts/save-docker-artifacts.sh`.

**Done when.** `curl` to the stand-in’s `/health` succeeds from the harness container, one streaming chat request is recorded as JSON, and `docker images` shows only slim Python images — no vLLM, TensorRT, or CUDA devel images.

**Artifact.** `artifacts/docker/<date>/` (image IDs, compose log, short run guide) and `results/docker/<date>/` (a copy). This is what later makes the CV Docker skills line true.

---

### M0.4 — kind dry run (local Kubernetes)

**Goal.** Practise applying a Deployment and a Service on a tiny local cluster. This is not GPU Kubernetes and not production.

**Steps.**

1. Tear down anything heavy first (`docker compose ... down` if the previous stack is still up and memory is tight). Install `kind` and `kubectl` into `/mnt/d/Projects/llm-serving/bin`, not into `/usr` on a path that might grow on the wrong disk. Example (check the current kind release tag on the day):

```bash
source /mnt/d/Projects/llm-serving/env/wsl-d-drive.sh
bash scripts/check-disk.sh
curl -L -o bin/kind "https://kind.sigs.k8s.io/dl/v0.27.0/kind-linux-amd64"
curl -L -o bin/kubectl "https://dl.k8s.io/release/$(curl -L -s https://dl.k8s.io/release/stable.txt)/bin/linux/amd64/kubectl"
chmod +x bin/kind bin/kubectl
kind version
kubectl version --client
```

2. Write `k8s/kind-config.yaml` for a **single-node** cluster (one control-plane). Keep it small.

3. Write `k8s/standin-deployment.yaml` and `k8s/standin-service.yaml` that run your **CPU stand-in image**, not vLLM. One replica. A `Service` of type `NodePort` or `ClusterIP` plus `kubectl port-forward`.

4. Create the cluster, load the local stand-in image into kind so it does not try to pull from a registry, apply the files, and time a successful request:

```bash
source /mnt/d/Projects/llm-serving/env/wsl-d-drive.sh
kind create cluster --name llm-dryrun --config k8s/kind-config.yaml
kind load docker-image llm-serving-standin:latest --name llm-dryrun   # use the image name you actually built
START=$(date +%s)
kubectl apply -f k8s/standin-deployment.yaml -f k8s/standin-service.yaml
kubectl wait --for=condition=available --timeout=180s deployment/standin
# port-forward and curl /health and one chat request
# ...
END=$(date +%s)
echo "seconds_from_apply_to_ok=$((END-START))"
```

5. Save `kubectl get pods -o wide`, `kubectl get svc`, the timing, and the curl output. Then **delete the cluster** so it does not sit in the 10 GB RAM cap:

```bash
kind delete cluster --name llm-dryrun
```

**Files to create.** `k8s/kind-config.yaml`, `k8s/standin-deployment.yaml`, `k8s/standin-service.yaml`.

**Done when.** A request to the stand-in succeeded after you applied your own files, the seconds-from-apply figure is written down, and the kind cluster has been deleted.

**Artifact.** `results/k8s/local/<date>/` with the YAML used, pod/service lists, curl output, and `timing.txt`. Do not describe this as production or GPU Kubernetes.

---

### M0.5 — Slurm-in-Docker dry run

**Goal.** Practise submitting a job with `sbatch` on a tiny local queue. Two containers on one laptop are not a multi-node supercomputer.

**Steps.**

1. Confirm kind is already deleted (`kind get clusters` is empty).

2. Write `docker/compose.slurm.yaml` plus a small `docker/slurm/` image based on `ubuntu:24.04` or `debian:bookworm-slim`, with `slurmctld`, two `slurmd` workers, and `munge`. Keep it minimal. Do not use a GPU image.

3. Write `slurm/job-hello.sh` that prints the hostname and date and exits 0.

4. Bring the stack up, submit the job, and save the queue and job log:

```bash
source /mnt/d/Projects/llm-serving/env/wsl-d-drive.sh
bash scripts/check-disk.sh
docker compose -f docker/compose.slurm.yaml up -d
# wait until sinfo shows two idle nodes, then:
docker compose -f docker/compose.slurm.yaml exec slurmctld sinfo
docker compose -f docker/compose.slurm.yaml exec slurmctld sbatch /jobs/job-hello.sh
docker compose -f docker/compose.slurm.yaml exec slurmctld squeue
# copy the slurm-*.out log into results/slurm/local/<date>/
docker compose -f docker/compose.slurm.yaml down
```

Exact service names depend on the compose file you write. Adjust the `exec` service name rather than guessing if a command fails.

**Files to create.** `docker/compose.slurm.yaml`, `docker/slurm/*`, `slurm/job-hello.sh`.

**Done when.** `sbatch` produced a job log with a completed job, `sinfo` showed the workers, and the stack has been stopped.

**Artifact.** `results/slurm/local/<date>/` with `sinfo`, `squeue`, the job script, and the job log. The resume line must later say this was a local setup on one machine, until Phase B exists.

---

## M1 — Harness, runbooks, optional Triton (Week 2, 10–12 hours, $0)

Goal of M1: the paid weekends are not spent debugging. The harness is the source of truth. Phase A and Phase B commands are written down and reviewed offline. Also write the eval gate, divergence script, roofline notebook skeleton, latency-trace helper, and KEDA/HPA YAML — all on the laptop, with no GPU images and no paid machine. Do not rent an H100 or an E2E VM this week unless M0 and the scripts already work, the interviews are done, and Sudarshan explicitly approves a launch (the default is no launch).

### M1.1 — Finish the harness

**Goal.** The same program can later hit vLLM and TensorRT-LLM, and already hits the CPU stand-in, with full metrics written to JSON.

**Steps.**

1. Extend the harness so it records, for each request: start time, TTFT ms, per-output-token times, output token count, error (if any). For the whole run: concurrency, prompt set, model name, base URL, p50/p99 TTFT, p50/p99 TPOT, total output tok/s, error count, wall time.

2. Add `$/1M tokens` from flags `--usd-per-hour` (or `--inr-per-hour`) and the measured output tok/s. If the rate is omitted, write `cost_per_1m_tokens: null` and do not invent a price.

3. Write YAML configs under `harness/configs/` for the stand-in, Phase A Qwen 72B FP8, Phase A Mixtral BF16, and Phase B 7B (base URL left as a placeholder).

4. Write `docs/metrics.md` with the exact definitions (when the TTFT clock starts, how TPOT is averaged, how tok/s and $/1M are computed). Follow those definitions in code.

5. Rebuild only the slim images and run against the stand-in at concurrency 1, 4, and 8. Confirm the JSON files are valid and the p50/p99 fields are present.

6. Add an optional hook that scrapes a `/metrics` URL during a run and stores the text beside the JSON. The CPU stand-in can expose a tiny fake `/metrics` page so this hook is testable on the laptop. Confirm real vLLM metric names later on the cloud machine.

**Files to create or update.** Harness source, `docs/metrics.md`, `harness/configs/*.yaml`, `harness/requirements.txt`.

**Done when.** Three JSON runs against the stand-in exist, a second person (or you, tomorrow) can explain every field from `docs/metrics.md`, and no GPU image was pulled.

**Artifact.** `results/docker/<date>/harness-standin-c1.json` (and `c4`, `c8`). These numbers are **not** CV numbers; they only prove the harness.

---

### M1.2 — Phase A runbook (offline; do not launch)

**Goal.** A paste-ready command list for the 2× H100 day, including alarms, volume use, and abort rules.

**Steps.** Write `docs/phase-a-runbook.md` that includes, in order:

1. Recheck [RunPod pricing](https://www.runpod.io/pricing). Use Secure Cloud 2× H100 SXM (Updated 2026-12-11).

2. Use the global volume `llm-serving_storage` (Updated 2026-12-11; it replaces the ~200 GB network volume and grows with the data), and download weights onto it (a small/cheaper pod is fine for the download). Set the container disk to about 150 GB for TensorRT-LLM engines and scratch. Do not download official Qwen2.5-72B **BF16**. Download the pinned checkpoints listed in `results/vllm/2xH100/prep-2026-12-11.md`, including `RedHatAI/Qwen2.5-72B-Instruct-FP8-dynamic` and `mistralai/Mixtral-8x7B-Instruct-v0.1`. Mixtral is Apache 2.0 and not gated. Put the Hugging Face token on the cloud machine as a RunPod secret, not by pasting the token into this repo.

3. Launch **one** 2× GPU pod attached to that volume. Set phone alarms at 6 hours and 8 hours. Record the instance type, GPU names, `nvidia-smi`, interconnect (PCIe vs SXM), the $/hour rate, and the date at the top of the day’s notes.

4. While weights finish (if needed), build and run intra-node NCCL tests (`scripts/nccl-intra.sh` — written here, executed only on the cloud machine). Save bus bandwidth in GB/s.

5. Start vLLM for Qwen 72B FP8. Suggested shape (confirm flags on the day; do not run this on the laptop):

```bash
# ON THE RUNPOD 2x GPU MACHINE ONLY. Do not run on the laptop.
vllm serve RedHatAI/Qwen2.5-72B-Instruct-FP8-dynamic \
  --tensor-parallel-size 2 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --host 0.0.0.0 --port 8000
```

6. Run the harness with `harness/configs/phase-a-qwen72b-fp8.yaml`. Save JSON under `results/vllm/2xH100/qwen72b-fp8/<date>.json`. Stop the vLLM server.

7. Start vLLM for Mixtral BF16, TP=2, `--max-model-len 8192`, `--dtype bfloat16`. Run the same harness config family. Save `results/vllm/2xH100/mixtral-bf16/<date>.json`. Stop the server.

8. Time-box TensorRT-LLM: build a TP=2 FP8 engine for the **Qwen** model first, following the official recipe you confirm that morning from the [TensorRT-LLM support matrix](https://nvidia.github.io/TensorRT-LLM/reference/support-matrix.html) and examples. If the engine is still building at the 6-hour alarm, decide immediately: either abort the build and keep vLLM + NCCL, or (only if you are well under budget) plan a later 2–3 hour session. Mixtral in TensorRT-LLM is extra, only if Qwen already produced a results file.

9. Copy `results/` and engine logs off the pod (to the volume and to your laptop at `/mnt/d/Projects/llm-serving/results`). Then **stop and terminate** the pod in the RunPod dashboard. Confirm it is no longer billing.

**Files to create.** `docs/phase-a-runbook.md`, `scripts/nccl-intra.sh`, Phase A harness configs if not already done.

**Done when.** The runbook is complete enough that you could paste it without inventing a step on the clock. No pod has been launched in this block.

**Artifact.** `docs/phase-a-runbook.md` committed to git.

---

### M1.3 — Phase B runbook and manifests (offline; do not launch)

**Goal.** k8s and Slurm files for two real VMs exist and have been sanity-checked locally where that is safe (YAML only; no vLLM image pull).

**Steps.**

1. Write `docs/phase-b-runbook.md` covering: add about ₹2,352 prepaid credits; recheck L4 ₹49/hour and taxes; launch **two full Linux GPU VMs with root** (L4); abort and switch to Cloud GPU VMs if the machine has no systemd or no root; install NVIDIA drivers + NVIDIA Container Toolkit if not already present; install k3s (server on VM1, agent on VM2); install the NVIDIA device plugin; apply `k8s/vllm-7b-deployment.yaml` and `k8s/vllm-7b-service.yaml` for `Qwen2.5-7B-Instruct` on **one** GPU (do not split 7B across the two VMs); install Slurm on both nodes; `sbatch` `slurm/job-bench.sh` and `slurm/job-nccl.sh`; run multi-node NCCL over Ethernet; copy results off; stop both VMs; set 6-hour and 8-hour alarms.

2. Write `k8s/vllm-7b-deployment.yaml` and `k8s/vllm-7b-service.yaml` with a placeholder image name, `resources.limits.nvidia.com/gpu: 1`, and a readiness probe on `/health` or `/v1/models`. **Do not `kubectl apply` this locally and do not pull the image.** Also draft `k8s/prometheus.yaml` and either `k8s/keda-scaledobject.yaml` or `k8s/hpa.yaml` that will later scale the 7B Deployment from a Prometheus query of vLLM’s waiting-request metric (confirm the exact name on the day, often something like `vllm:num_requests_waiting`). Do not apply these locally.

3. Write `scripts/nccl-multinode.sh`, `slurm/job-bench.sh`, and `slurm/job-nccl.sh` with `#SBATCH` headers for two nodes, one GPU each. They will not be submitted locally except as a syntax check if your local Slurm dry-run image can parse them.

4. Add a short “if TIR is a container, switch to a Cloud GPU VM” warning at the top of the runbook.

**Files to create.** `docs/phase-b-runbook.md`, `k8s/vllm-7b-*.yaml`, `k8s/prometheus.yaml`, `k8s/keda-scaledobject.yaml` or `k8s/hpa.yaml`, `scripts/nccl-multinode.sh`, `scripts/cost_sweep.py`, `slurm/job-bench.sh`, `slurm/job-nccl.sh`.

**Done when.** The runbook and manifests are committed, and a local `kubectl apply --dry-run=client` (no cluster needed for client dry-run) succeeds on the 7B YAML.

**Artifact.** The committed runbook and YAML. No E2E VM launched in this block.

---

### M1.4 — Optional Triton on the laptop

**Goal.** A tiny Triton demo over HTTP, only if `D:` still has plenty of free space and M1.1–M1.3 are already done. Otherwise **skip**. Official Triton images can be many GB and are not worth filling the disk for.

**Steps (only if you are doing this).** Check `df -h /mnt/d`. If free space is under about 40 GB, skip. Prefer a **CPU** Triton image if you proceed, serve a tiny test model or a simple identity/add model (not 7B), hit it with HTTP, and record request time plus a metrics snapshot. Tear the container down and prune the image if you need the space back.

**Files to create.** A small `triton/models/...` model folder if you proceed.

**Done when.** Either you have a results JSON, or you have written `results/triton/local/SKIPPED.md` with the reason (disk, time, or both).

**Artifact.** `results/triton/local/<date>.json` or `results/triton/local/SKIPPED.md`. Omit the CV Triton bullet if skipped.

---


### M1.5 — Correctness eval gate (script and threshold, no GPU scores)

**Why.** A serving change, a precision change, or a tensor-parallel change can quietly alter the words the model writes. The gate is a small, repeatable check that says PASS or FAIL against a rule you wrote down *before* you saw the GPU scores. That is the personal-scale version of a “trusted release criterion.” Use a fixed prompt file plus a small slice of GSM8K (a grade-school math set) through **lm-evaluation-harness** (`lm-eval`). Do not pull GPU server images onto the laptop. Dry-run the script against the CPU stand-in; the stand-in will fail the math, and that is fine — you are testing the plumbing.

**Steps.**

1. Write `eval/prompts/fixed.jsonl` with a fixed list of short prompts (for example 30) and, where there is a single obvious answer, a reference string.
2. Store a fixed GSM8K subset of about 50 items in `eval/gsm8k_subset.json` (same items every run, fixed IDs). Keep the file on `D:`.
3. Write `docs/eval-gate-threshold.md` **now**, before any GPU run. State the policy in writing, for example: fail if two runs of the *same* config disagree on more than 2 of 50 GSM8K items (that is your noise budget); fail if vLLM vs TensorRT-LLM greedy outputs differ on more than 5 of the 30 fixed prompts; fail if 7B FP8 vs BF16 greedy token agreement falls below a percentage you chose; fail if 7B TP1 vs TP2 greedy agreement falls below a percentage you chose. You may pick those limits as a design choice. Do not later quietly loosen them to make a run look good.
4. Write `eval/run_gate.py` so that it runs the fixed prompts (greedy decoding, temperature 0) and the GSM8K subset against a given base URL, repeats the same config twice to measure run-to-run noise, compares configs you point it at, and prints a single `PASS` or `FAIL` line plus a markdown report. Use `lm-eval` for the GSM8K subset if it can talk to an OpenAI-compatible endpoint; if the laptop install of `lm-eval` is too heavy, wrap a tiny local runner and use `lm-eval` on the cloud machine later. Either way the script’s output shape must be the same.
5. Dry-run against the CPU stand-in. Confirm you get a `FAIL` (fake answers) and a valid report file, not a crash.

**Done when.** The threshold file is committed, the script prints `PASS` or `FAIL`, a stand-in dry-run report exists, and no 7B/72B model was downloaded.

**Artifact.** `docs/eval-gate-threshold.md`, `eval/run_gate.py`, `results/eval-gate/standin-dryrun/<date>.md`.

---

### M1.6 — FLOPs/roofline notebook skeleton (no numbers yet)

**Why.** A roofline is a simple picture of how close you are to a GPU’s theoretical limits. Prefill (reading the prompt) is often **compute-bound** (limited by how fast the GPU can do math). Decode (writing the reply, one word-piece at a time) is often **memory-bandwidth-bound** (limited by how fast the GPU can read the weights). **MFU** (model FLOPs utilization) is achieved math as a percentage of the card’s peak math rate. **MBU** (memory bandwidth utilization) is achieved memory traffic as a percentage of the card’s peak bandwidth. You will fill this notebook in M4 from measurements you already have. No extra GPU time.

**Steps.**

1. Create `notebooks/roofline.ipynb` with markdown that explains prefill vs decode, MFU, and MBU in the same plain language as above, plus code cells with formulas only.
2. Leave peak FLOPs and peak bandwidth as inputs you will type from the NVIDIA datasheet for the **exact SKU you rented** (H100 PCIe and H100 SXM are not the same; PCIe memory bandwidth is lower). For orientation only, published H100 SXM figures are often about 1979 TFLOPS dense FP8 and about 3.35 TB/s of HBM3, and H100 PCIe is lower (HBM2e often quoted around 2.0 TB/s). Confirm from the datasheet on the day. Do not invent an achieved MFU or MBU now.
3. For a dense model, a common planning formula is about `2 × parameters × tokens` FLOPs for a forward pass, and about `parameters × bytes_per_parameter` bytes read per decoded token. Mixtral is a mixture-of-experts model, so use *active* parameters for compute and *total* parameters for weight reads, and say so in the notebook. These are estimates; write that down.
4. The notebook should read a results JSON path and compute MFU/MBU once those files exist. Until they exist, cells should run without fake answers (print “not measured”).

**Done when.** The notebook runs on the laptop with empty or missing results and does not invent percentages.

**Artifact.** `notebooks/roofline.ipynb` committed to git.

---

### M1.7 — Cross-platform divergence script and tolerance

**Why.** The same 7B model on an H100 and on an L4 (or A40) should usually write the same greedy tokens, but numerics and attention kernels can differ. You will record the logprob (the log of the probability of each token) under greedy decoding, find the first token that diverges, and see whether switching the attention backend (the library that computes attention, such as FlashAttention or xFormers — confirm the vLLM flag on the day) moves that first mismatch. Write the tolerance before you look at the traces.

**Steps.**

1. Write `docs/divergence-tolerance.md` now. A reasonable policy: greedy tokens should match; log a warning if the maximum absolute logprob difference on matched tokens exceeds a limit you chose (for example 1e-3); start an investigation at the first token mismatch; retry with a different attention backend and record whether the first mismatch index moves.
2. Write `scripts/divergence.py` so it (a) sends the same fixed prompts with `temperature=0` and logprobs enabled, (b) saves a per-token trace (token string, token id, logprob) for one machine, (c) compares two traces, (d) prints the first divergent index, the two tokens, and the logprob delta, and (e) exits 0 even when they diverge — the report is the result, not a crash.
3. Dry-run by comparing two slightly edited fake traces on the laptop.

**Done when.** The tolerance file is committed, and the script reports the first divergence on the fake traces.

**Artifact.** `docs/divergence-tolerance.md`, `scripts/divergence.py`, `results/divergence/dryrun/<date>.md`.

---

### M1.8 — Latency-trace helper and short Nsight recipe

**Why.** A single tok/s number does not say whether a gap is queueing, slow prefill (TTFT), or slow decode (TPOT). The helper joins the harness timings with vLLM `/metrics` and, on the cloud machine only, a short Nsight Systems timeline.

**Steps.**

1. Write `scripts/latency_trace.py` to take a harness JSON, an optional `/metrics` snapshot or scrape URL, and write a per-request (or per-run, if per-request IDs are not available) breakdown of queue wait, TTFT/prefill, and TPOT/decode, plus the vLLM minus TensorRT-LLM gap in ms at p50 and p99.
2. Write `scripts/nsys-short.sh` for the **cloud machine only**. It should wrap a short, fixed harness run, for example `nsys profile -o <path> --stats=true -- <server or a short client burst>`, then copy the report into `results/trace/`. Do not install or run Nsight on the laptop. Do not profile for hours; one or two minutes of a fixed workload is enough.
3. Dry-run `latency_trace.py` on stand-in harness JSON plus a fake metrics text file.

**Done when.** The script writes a breakdown table from the fake inputs, and the Nsight wrapper is a committed script that is clearly marked “cloud only.”

**Artifact.** `scripts/latency_trace.py`, `scripts/nsys-short.sh`, `results/trace/dryrun/<date>.md`.

---

## M2 — Phase A: 2× H100 bake-off and intra-node NCCL (Week 3)

Goal of M2: measured vLLM numbers for Qwen 72B FP8 and Mixtral BF16, intra-node NCCL bandwidth, and TensorRT-LLM for Qwen if the clock allows, then — only after those core files are saved — the latency-gap trace, the H100 legs of the eval gate, and H100 7B greedy logprobs. Plan **8 hours** for the core bake-off and **2 to 3 extra hours** on the same machine (~$8–12). Set phone alarms at 6 hours (TensorRT-LLM decision), 8 hours (core must be saved; start extra work or stop), and 11 hours (hard stop). 8–10 hours of unpaid prep come first. **Do not start this block until M0 and M1 are done, both interviews are done, and the runbook is reviewed.**

### M2.0 — Final unpaid prep

**Goal.** The volume, alarms, and runbook are ready so the expensive machine is not used for setup.

**Steps.** Recheck prices. Confirm the Hugging Face token works (do not commit it). Prefetch the pinned checkpoints onto the global volume `llm-serving_storage` if you can do that on a cheaper machine (Updated 2026-12-11: Mixtral is Apache 2.0 and not gated, so there is no licence to accept). Charge the phone, set 6-hour, 8-hour, and 11-hour alarms as reminders you will arm when the pod starts. Read the runbook out loud once.

**Done when.** Weights are on a volume (or you have a clear plan to download during NCCL), and you know the stop/terminate clicks in the RunPod UI.

**Artifact.** A short `results/vllm/2xH100/prep-<date>.md` listing the volume ID, the checkpoint repos, and the rate you expect to pay. Written as `results/vllm/2xH100/prep-2026-12-11.md`. No 2× H100 launch is required to finish this block if the volume was filled on a cheaper pod; otherwise start the download at the beginning of M2.1.

---

### M2.1 — Launch, record, arm alarms

**Goal.** One 2× H100 SXM Secure Cloud pod is running, attached to the global volume, and you have already recorded the facts you will need for $/1M tokens (Updated 2026-12-11).

**Steps.** Follow `docs/phase-a-runbook.md`. Record GPU names, `nvidia-smi`, driver/CUDA, PCIe vs SXM, hourly rate, region, and start time (Asia/Calcutta). Arm the alarms. Clone or copy `/mnt/d/Projects/llm-serving` onto the machine (git pull, or rsync). Do not start a second pod.

**Done when.** `nvidia-smi` shows two 80 GB GPUs on **one** machine, the volume is mounted, and alarms are on.

**Artifact.** `results/vllm/2xH100/<date>-machine.md` with those facts.

---

### M2.2 — Intra-node NCCL

**Goal.** Your own allreduce and allgather bus-bandwidth figures on these two GPUs.

**Steps.** Run `scripts/nccl-intra.sh` on the pod (build [nccl-tests](https://github.com/NVIDIA/nccl-tests) on the **cloud** machine if needed). Save the raw logs and a short markdown table of bus bandwidth in GB/s versus a stated peak for this machine (PCIe or SXM — write which one you actually got).

**Done when.** The markdown file has at least one allreduce and one allgather figure, with message sizes and the command used.

**Artifact.** `results/nccl/2xH100/<date>.md` plus raw logs in the same folder.

---

### M2.3 — vLLM, Qwen2.5-72B-Instruct FP8, TP=2

**Goal.** The centrepiece measurement.

**Steps.** Start vLLM with `--tensor-parallel-size 2` on the pre-quantized FP8 checkpoint. Confirm it did **not** load official BF16 weights. Run the harness at the concurrencies written in the config (decide these in M1; do not invent new ones on the clock unless a run OOMs — then shorten context, lower concurrency, and record what you actually used). Save JSON. Stop vLLM.

**Done when.** `results/vllm/2xH100/qwen72b-fp8/<date>.json` exists, contains p50/p99 TTFT and TPOT, tok/s, the command line, the checkpoint name, concurrency, context length, GPU type, rate, and date, and was produced by your harness.

**Artifact.** That JSON file, plus the vLLM server log.

---

### M2.4 — vLLM, Mixtral 8x7B Instruct BF16, TP=2

**Goal.** The second model, same machine, same harness shape.

**Steps.** Start vLLM on the official BF16 Mixtral Instruct checkpoint, TP=2. Run the harness. Save JSON. Stop vLLM.

**Done when.** `results/vllm/2xH100/mixtral-bf16/<date>.json` exists with the same fields as M2.3.

**Artifact.** That JSON file, plus the server log.

---

### M2.5 — TensorRT-LLM for Qwen (time-boxed)

**Goal.** A side-by-side with vLLM for the main model, if the engine builds in time.

**Steps.** Follow the runbook. Build Qwen first. If the 6-hour alarm fires and the engine is not ready, stop the build, write `results/trtllm/2xH100/qwen72b-fp8/ABORTED.md` with the reason and elapsed time, and skip Mixtral-in-TRT. If the serve starts, run the **same** harness questions and concurrency as M2.3. Record engine build time and engine size.

**Done when.** Either a comparable JSON file exists, or an honest ABORTED note exists. Do not keep the pod up overnight to finish a build.

**Artifact.** `results/trtllm/2xH100/qwen72b-fp8/<date>.json` (and engine metadata) or `ABORTED.md`.

---

### M2.6 — Latency gap trace (vLLM vs TensorRT-LLM, plus Nsight)

**Why.** The bake-off tells you *that* one server is faster. This block asks *where* the milliseconds went: queue wait, prefill/TTFT, or decode/TPOT — and, with a short Nsight Systems profile, whether the gap looks like GPU kernels, CPU scheduling, or communication. This is the personal-scale version of “trace a latency gap from end-to-end timing down to a server or kernel cause, and quantify it.”

**Steps.**

1. Do this only after `results/vllm/2xH100/qwen72b-fp8/<date>.json` exists. If TensorRT-LLM also finished, compare the two. If it was aborted, still produce a vLLM-only breakdown (queue wait, TTFT, TPOT) and say that the gap versus TensorRT-LLM was not measured.
2. Re-run a short, fixed harness load against each finished server (same prompts, same concurrency). Scrape `/metrics` during the run (vLLM; for TensorRT-LLM, use whatever equivalent the serve exposes, or rely on the harness if it has no `/metrics`). Confirm metric names on the installed version.
3. Run `scripts/latency_trace.py` and write p50/p99 queue wait, TTFT, and TPOT for each server, and the signed gap in ms (vLLM minus TensorRT-LLM, or “n/a”).
4. On the **cloud machine only**, run `scripts/nsys-short.sh` once for vLLM and once for TensorRT-LLM (if it is running), each on the same short workload. Copy the Nsight reports into `results/trace/2xH100/`. Write a few sentences on where time went. Do not claim a root cause you cannot see in the profile.
5. Time-box this block to about one of the extra hours. If Nsight is missing from the image, try a quick install on the cloud machine only; if that slips, keep the metrics breakdown and write “Nsight not captured” in the report.

**Done when.** A markdown report has the gap in ms (or an honest “TensorRT-LLM not measured”), a queue/TTFT/TPOT breakdown, and either an Nsight note or a clear skip reason.

**Artifact.** `results/trace/2xH100/<date>/breakdown.md` plus metrics snapshots and any Nsight files.

---

### M2.7 — 7B eval-gate legs and H100 greedy logprobs

**Why.** The 72B FP8 model does not fit at TP=1, and Mixtral BF16 does not either. The 7B model does fit at TP=1 and TP=2, and in both FP8 and BF16, so it is the honest vehicle for those comparisons. You also need H100 greedy logprob traces so Phase B can compare them with L4 or A40.

**Steps.**

1. Only start this after the core 72B vLLM file (and NCCL) are saved, and after M2.6 if both servers were up. Download `Qwen2.5-7B-Instruct` onto the existing volume (about 15 GB), not onto the laptop.
2. Run `eval/run_gate.py` on this machine for, at least: (a) 7B BF16 TP=1 vs TP=2, (b) 7B BF16 vs 7B FP8 at the same TP, and (c) if the 72B TensorRT-LLM server finished, vLLM vs TensorRT-LLM on the *same* 72B FP8 checkpoint using the fixed prompt set (a full GSM8K pass on 72B is optional if the clock is tight; say so). Repeat each compared config twice for noise.
3. Save greedy logprob traces with `scripts/divergence.py` for Qwen2.5-7B on H100, using the same prompts and, if time allows, two attention backends. You will compare these traces with L4 in M3. Do not invent a first-divergent-token index yet.
4. Time-box this to the remaining extra 2–3 hour window. If you must cut, keep (in order): 7B H100 logprobs, then TP1 vs TP2, then FP8 vs BF16, then 72B vLLM vs TensorRT-LLM prompts.

**Done when.** At least the 7B H100 logprob traces exist, and any eval-gate configs you had time for have a PASS/FAIL report that cites `docs/eval-gate-threshold.md`. Configs you skipped are listed as “not measured.”

**Artifact.** `results/eval-gate/2xH100/<date>/` and `results/divergence/h100-7b/<date>/`.

---

### M2.8 — Copy off and stop the pod

**Goal.** Billing stops, and every result is on `D:\Projects\llm-serving`.

**Steps.** Copy `results/` (including `trace/`, `eval-gate/`, and `divergence/h100-7b/` if you produced them), logs, and the exact commands into `/mnt/d/Projects/llm-serving`. Confirm the files open locally. Stop and terminate the pod in the dashboard. Watch the UI until it is not billing. Leave the volume in place until you have double-checked the files, then delete the volume when you no longer need the weights (it still costs a little each month).

**Done when.** The laptop repo has the result files, and the pod is stopped. If the volume is still needed for a possible short TRT follow-up *inside the budget*, note that; otherwise delete it.

**Artifact.** A line in `results/vllm/2xH100/<date>-machine.md` with stop time, hours billed, and dollars actually charged (from the RunPod billing page, not an estimate).

---

## M3 — Phase B: two E2E VMs, k3s, Slurm, Ethernet NCCL (Week 4)

Goal of M3: a real two-machine k3s deploy of vLLM 7B, Slurm `sbatch` on both nodes, a multi-node NCCL figure you can compare with Phase A, the L4 (or A40) side of the numerical-divergence check, and a time-boxed latency–cost sweep plus a 1→2 replica autoscaler. 8 hours on two L4s (10 if setup slips). **7B does not need two machines for memory — say that in the notes.** Two VMs mean at most two replicas. If setup is slow, finish k3s, 7B serve, Slurm, NCCL, and the L4 logprobs first; treat the autoscaler as the last stretch, but try to land both the knee plot and one actual scale-up.

### M3.0 — Wallet, launch, root check

**Goal.** Two full Linux GPU VMs with root are running, or you have switched to Cloud GPU VMs because TIR was container-backed.

**Steps.** Recheck [E2E GPU Cloud prices](https://www.e2enetworks.com/gpu-cloud). Confirm about ₹2,352 of prepaid credits (plus a GST buffer). Launch two on-demand 1× L4 VMs, not a committed term. SSH in. Confirm `systemd` is running and you have root (`systemctl`, `sudo -n true` or you are root). If not, stop those instances and launch Cloud GPU VMs instead. Record public/private IPs, GPU type, the ₹/hour rate, and start time. Arm 6-hour and 8-hour alarms. Copy the repo onto both VMs.

**Done when.** Two VMs, one GPU each, root + systemd, alarms on.

**Artifact.** `results/k8s/e2e/<date>-machines.md` with those facts. Include a one-line note if you had to switch off TIR containers.

---

### M3.1 — k3s and the NVIDIA device plugin

**Goal.** Kubernetes on both VMs can see a GPU.

**Steps.** Follow `docs/phase-b-runbook.md`. Typical shape (confirm installer flags on the day):

```bash
# VM1 (server) — run only on the E2E VMs
curl -sfL https://get.k3s.io | sh -s - --write-kubeconfig-mode 644 --tls-san <VM1_IP> --node-ip <VM1_IP>
sudo cat /var/lib/rancher/k3s/server/node-token

# VM2 (agent)
curl -sfL https://get.k3s.io | K3S_URL=https://<VM1_IP>:6443 K3S_TOKEN=<token> sh -s - --node-ip <VM2_IP>

# After NVIDIA Container Toolkit is installed on both:
# apply the NVIDIA device plugin (pin a current documented version on the day)
kubectl get nodes -o wide
kubectl describe nodes | grep -i nvidia
```

**Done when.** `kubectl get nodes` shows two Ready nodes, and at least one node reports a GPU resource.

**Artifact.** `results/k8s/e2e/<date>/nodes.txt` and device-plugin pod status.

---

### M3.2 — Deploy vLLM serving Qwen2.5-7B-Instruct

**Goal.** A Deployment and a Service on k3s, scheduled onto a GPU, answering the harness.

**Steps.** Apply `k8s/vllm-7b-deployment.yaml` and `k8s/vllm-7b-service.yaml`. Time the interval from apply until a successful `/v1/models` or chat request. Confirm the pod landed on a GPU node (`kubectl get pods -o wide`). Run the harness with `harness/configs/phase-b-qwen7b.yaml` if the service is reachable; if time is tight, a successful `curl` plus pod evidence is the minimum. This is a 7B single-GPU serve, not TP=2.

**Done when.** A request succeeded, the apply-to-OK seconds are recorded, and you have a GPU-scheduled pod list.

**Artifact.** `results/k8s/e2e/<date>/` (YAML used, `kubectl` dumps, timing, curl or harness JSON). Also `results/vllm/e2e-7b/<date>.json` if the harness ran.

---

### M3.3 — Slurm across both VMs, submit with sbatch

**Goal.** A two-node Slurm queue you installed yourself, with job logs from `sbatch`.

**Steps.** Install Munge + Slurm on both VMs (controller on VM1, `slurmd` on both). Use one `slurm.conf` with both hostnames. Submit `slurm/job-hello.sh`, then `slurm/job-bench.sh` and `slurm/job-nccl.sh`. Save `sinfo`, `squeue`, and the job logs.

**Done when.** At least one `sbatch` job has a completed log, and `sinfo` shows both nodes.

**Artifact.** `results/slurm/e2e/<date>/`.

---

### M3.4 — Multi-node NCCL over Ethernet

**Goal.** The same style of allreduce/allgather test as Phase A, but across two machines on an ordinary network.

**Steps.** Run `scripts/nccl-multinode.sh` via `sbatch` if that script is ready, or directly with MPI across both VMs. Save bus bandwidth in GB/s. Write a short comparison with `results/nccl/2xH100/<date>.md`. Do not treat a much lower Ethernet number as a failed test.

**Done when.** `results/nccl/e2e-multinode/<date>.md` has at least one allreduce figure, the network type (Ethernet), and a comparison sentence with the intra-node result.

**Artifact.** That markdown file plus raw logs.

---

### M3.5 — Cross-platform numerical divergence (7B on L4 or A40 vs H100)

**Why.** You already have greedy logprob traces from H100 (M2.7). Running the same Qwen2.5-7B, same prompts, same greedy settings on the L4 or A40 lets you find the first token that disagrees and test whether the attention backend is the cause. This is the personal-scale version of “root-cause a numerical divergence between two hardware platforms and define the acceptance threshold.”

**Steps.**

1. Serve Qwen2.5-7B-Instruct on one Phase B GPU with the same checkpoint family you used on H100 (say so if you had to use a different file). Greedy decoding, logprobs on, same `scripts/divergence.py` prompts.
2. Compare the new trace with `results/divergence/h100-7b/<date>/`. Record the first divergent token index, the two tokens, and the logprob delta. If tokens all match, report the maximum absolute logprob difference and whether it stayed inside `docs/divergence-tolerance.md`.
3. If they diverge, switch the vLLM attention backend on the L4 (and, if the H100 traces already include a second backend, use that comparison too). Record whether the first mismatch index moves. Do not claim a kernel name you did not actually isolate.
4. If an eval-gate config was skipped on H100 (for example 7B FP8 vs BF16), you may run it here if time remains.

**Done when.** A report cites the tolerance file, gives a first-divergent index or “no token mismatch,” and states what the attention-backend retry did, or that it was skipped.

**Artifact.** `results/divergence/<date>/report.md` plus the L4/A40 traces.

---

### M3.6 — Latency–cost sweep and autoscaling on k3s

**Why.** Batching and concurrency change both the slow tail (p99) and the dollars per million tokens. The “knee” is the point on that curve where tightening cost makes p99 jump, or where spending more barely helps the tail. You then feed a waiting-request signal into KEDA (Kubernetes Event-Driven Autoscaling) or an HPA (Horizontal Pod Autoscaler) so replicas go from 1 to 2 when the queue grows. This is a two-VM demo, not a production autoscaler.

**Steps.**

1. With one vLLM 7B replica, run `scripts/cost_sweep.py` across a small grid of `max-num-seqs` (or the equivalent flag on your vLLM version) and client concurrency. For each point record p99 TTFT, p99 TPOT or end-to-end latency, tok/s, and $/1M tokens at the E2E rate you actually pay. Plot p99 latency vs $/1M tokens and mark the knee you pick, with one paragraph of why.
2. Scrape vLLM `/metrics` into Prometheus on k3s (use `k8s/prometheus.yaml`). Confirm the waiting-request metric name (often `vllm:num_requests_waiting`).
3. Apply KEDA or an HPA custom metric so the Deployment scales from 1 to **2** replicas (you only have two GPUs). Generate enough waiting requests to see a second pod become Ready, then let the load drop and, if time allows, see it scale back. Save `kubectl get hpa` or the KEDA ScaledObject status and a short timeline.
4. Time-box this. The sweep and the knee plot are required. The live 1→2 scale-up is required if at all possible; if the operator install slips, keep Prometheus scraping, save the YAML, write what blocked you, and do not pretend it scaled.

**Done when.** A plot and a chosen knee exist with the numbers taken from the sweep, and either a recorded 1→2 scale event or an honest skip reason.

**Artifact.** `results/autoscale/e2e/<date>/` with the sweep CSV, the plot, `knee.md`, metrics, and kubectl/KEDA logs.

---

### M3.7 — Copy off and stop both VMs

**Goal.** Billing stops on both machines.

**Steps.** Copy all new `results/` files to `/mnt/d/Projects/llm-serving`, including `divergence/` and `autoscale/e2e/` if you produced them. Confirm they open. Stop both VMs in the E2E dashboard (do not only disconnect SSH). Confirm billing has stopped. Delete the VMs when you no longer need them, so leftover disk does not trickle-charge.

**Done when.** Results are on `D:`, both VMs are stopped, and actual rupees charged are recorded from the billing page.

**Artifact.** A line in `results/k8s/e2e/<date>-machines.md` with stop time and rupees actually charged.

---

## M4 — Results write-up and CV placeholders (end of week 4, 4–6 hours, $0)

**Goal.** One honest results table, a filled roofline notebook from already-saved numbers, and CV wording that only uses numbers from files you saved. No extra GPU spend.

### M4.1 — Results table

**Steps.** Write `results/SUMMARY.md` with a table for every run that has a JSON or markdown artifact: model, precision, checkpoint, GPUs, TP, concurrency, context, p50/p99 TTFT, p50/p99 TPOT, tok/s, $/1M tokens (or ₹/1M), NCCL intra-node GB/s, NCCL Ethernet GB/s, k3s apply-to-OK seconds, dates, and links to the files. Also link the five workstream reports: latency-gap ms, eval-gate PASS/FAIL, roofline MFU/MBU, first divergent token, and the autoscale knee. If a run is missing, write “not measured” — never fill a gap with a guess. Include the actual dollars and rupees billed.

**Done when.** Every number in `SUMMARY.md` can be traced to a file under `results/`.

**Artifact.** `results/SUMMARY.md`.

---

### M4.2 — Fill CV bullets only from saved results

**Steps.** Copy the templates from section 12 into `cv/bullets.md`. Replace a placeholder only when the cited file exists. Leave any unmeasured line out. State clearly: personal two-VM cluster, not production; intra-node vs Ethernet; which checkpoint you used for Qwen FP8; which GPU you actually rented.

**Done when.** No square-bracket placeholder remains in any bullet you plan to paste, and every number has a file path next to it.

**Artifact.** `cv/bullets.md`.

---

### M4.3 — Fill the roofline notebook (no extra GPU)

**Why.** This is the FLOPs funnel: achieved throughput versus the H100 theoretical limits, with MFU for compute-bound prefill and MBU for memory-bandwidth-bound decode. Use only numbers you already saved in M2. No extra GPU time.

**Steps.**

1. Open `notebooks/roofline.ipynb`. Type the peak FLOPs and peak bandwidth from the datasheet for the SKU you actually rented (write PCIe or SXM).
2. Point the notebook at the saved Phase A harness JSON files. Compute and display MFU and MBU for prefill and decode. If a needed field is missing, write “not measured” rather than guessing.
3. Export a short markdown report, including the formulas, the peaks you used, and a one-paragraph reading of the funnel (for example, “decode is far from the bandwidth roofline” — but only if the numbers you computed say that).

**Done when.** The exported report’s percentages are computed from saved JSON and a cited peak, with no invented inputs.

**Artifact.** `results/roofline/<date>.md` plus the filled notebook.

---

## M5 — Optional: existing FP8 kernel (week 5 only)

Do this only if M2–M4 are already saved, energy remains, and the running total is still inside the $65–80 target (hard ceiling $100). About 12–15 hours, of which about 4 hours on 1× L4.

**Goal.** Re-run or plug in your existing weight-only FP8 split-K GEMV for Llama-3.2-3B decode on an L4. A careful microbench is enough. Do not try to force it into the 72B server unless it is clearly going well.

**Done when.** `results/plugin/<date>.json` has cosine versus a reference and kernel time in µs. End-to-end tok/s versus the built-in FP8 path is included **only** if the plugin actually ran inside a server.

**Artifact.** That JSON file. Omit the CV bullet if M5 did not happen.

---

## 7. Cost-safety checklist (print this before every paid session)

- [ ] Interviews (17 and 20 Nov 2026) are already done
- [ ] M0 and M1 artifacts exist; harness works against the stand-in
- [ ] Today’s price page was rechecked
- [ ] Phase A: one 2× H100 SXM Secure Cloud machine, not two 1× machines, not Community, not Lambda (Updated 2026-12-11)
- [ ] Phase A: pre-quantized Qwen FP8 only — no official 72B BF16
- [ ] Weights are on a volume, or NCCL will run while they download
- [ ] Phase B: two on-demand L4 VMs, wallet has ~₹2,352 plus GST buffer, no committed term
- [ ] Phone alarms set for 6 hours, 8 hours, and (Phase A) 11 hours
- [ ] Extra Phase A work (trace, 7B eval, logprobs) starts only after 72B vLLM and NCCL files are saved
- [ ] You know the exact UI click that **stops** billing
- [ ] You will copy results off **before** you stop, then confirm the UI shows stopped
- [ ] Running total is still under the $75–90 target; you will not start a session that would cross $100
- [ ] Eval-gate and divergence thresholds were written before you looked at GPU scores

---

## 8. Sources (all times Asia/Calcutta)

- RunPod pricing, page updated 12 Nov 2026, read 15 Nov 2026: https://www.runpod.io/pricing
- E2E GPU Cloud (L4 ₹49/hr, A40 ₹96/hr, ex-tax), read 15 Nov 2026: https://www.e2enetworks.com/gpu-cloud
- E2E A40 page, ₹96/hr, read 15 Nov 2026: https://www.e2enetworks.com/gpus/nvidia-a40
- E2E TIR billing FAQ (24-hour prepaid credit check; GST on credits), updated 12 Nov 2026: https://docs.e2enetworks.com/tir/tir-billing/faq/
- E2E TIR instance billing options, updated 13 Nov 2026: https://docs.e2enetworks.com/tir/tir-instance/concepts/billing-options/
- Lambda pricing, read 15 Nov 2026 (listed rates take effect 16 Nov 2026, 5:30 AM IST): https://lambda.ai/pricing
- TensorRT-LLM support matrix, read 15 Nov 2026: https://nvidia.github.io/TensorRT-LLM/reference/support-matrix.html
- vLLM FP8 docs, read 15 Nov 2026: https://docs.vllm.ai/en/latest/features/quantization/llm_compressor/fp8/
- RedHatAI Qwen2.5-72B-Instruct FP8-dynamic checkpoint (not the official Qwen file), checked 15 Nov 2026: https://huggingface.co/RedHatAI/Qwen2.5-72B-Instruct-FP8-dynamic
- USD/INR mid-market rate about ₹94.24 on 15 Nov 2026: https://fxconverter.tech/usd-to-inr/history
- Anthropic, Performance Engineer, Inference Systems, Representative Projects, read 18 Nov 2026: https://job-boards.greenhouse.io/anthropic/jobs/5224564008

---

## 9. Resume bullet templates

Copy these only after the matching results file exists. Leave placeholders empty until then.

- Compared tensor-parallel vLLM and TensorRT-LLM serving of Qwen2.5-72B-Instruct (FP8, checkpoint [REPO]) on a rented 2×[H100 80GB or A100 80GB] (TP=2) with a shared test program: [X vs Y tok/s] at concurrency [C] and context [L], p50/p99 TTFT [A]/[B] vs [A2]/[B2] ms, p50/p99 TPOT [D]/[E] vs [D2]/[E2] ms, [$Z vs $Z2] per 1M tokens (measured [DATE]; results/vllm/2x[GPU]/qwen72b-fp8/[date].json and results/trtllm/2x[GPU]/qwen72b-fp8/[date].json). If TensorRT-LLM did not finish, keep only the vLLM sentence.
- Served Mixtral 8x7B Instruct (BF16, TP=2) with vLLM on the same 2×[GPU] machine: [X tok/s] at concurrency [C] and context [L], p50/p99 TTFT [A]/[B] ms, p50/p99 TPOT [D]/[E] ms, [$Z] per 1M tokens (results/vllm/2x[GPU]/mixtral-bf16/[date].json). Add a TensorRT-LLM clause only if that engine actually finished.
- Ran NCCL allreduce and allgather on the 2×[GPU] machine and recorded [BB] GB/s bus bandwidth (intra-node), then the same tests across two E2E [L4 or A40] VMs over Ethernet at [BB2] GB/s, plus logs from the TP=2 serve (results/nccl/2x[GPU]/[date].md and results/nccl/e2e-multinode/[date].md).
- Installed k3s and the NVIDIA device plugin on two [L4 or A40] VMs, then deployed vLLM serving [Qwen2.5-7B-Instruct or Mistral-7B] as a Kubernetes Deployment and Service; a request succeeded [T] s after apply (results/k8s/e2e/[date]/). Swept max-num-seqs and concurrency, chose a knee at p99 [L] ms and [$Z] per 1M tokens, and scaled replicas 1→2 with [KEDA or HPA] on [num_requests_waiting or the metric you actually used] (results/autoscale/e2e/[date]/). This was a personal two-VM cluster (at most two replicas), not a production platform. Mention the laptop kind dry run only as preparation, not as the claim. Drop the sweep/autoscaler sentence if that artifact does not exist.
- Installed Slurm across the same two VMs and submitted the benchmark and NCCL tests with sbatch, saving the queue and job logs (results/slurm/e2e/[date]/). This was a two-node personal setup, not a shared research cluster.
- Packaged the serving and test stack with Docker so the same image ran on the laptop dry run, the rented 2× GPU machine, and the E2E VMs (artifacts/docker/[date]/). Use this after M0.3 so the existing CV skills line is backed by a project.
- Optional: Set up a Triton Inference Server model folder and served a [tiny test] model over HTTP on my laptop, recording [L] ms request time (results/triton/local/[date].json). Omit this bullet if you skipped Triton.
- Traced a [G] ms p99 gap between vLLM and TensorRT-LLM for Qwen2.5-72B-Instruct (FP8) on a rented 2×[H100 80GB or A100 80GB] (TP=2): queue wait [Q] vs [Q2] ms, prefill/TTFT [P] vs [P2] ms, decode/TPOT [D] vs [D2] ms; a short Nsight Systems profile pointed to [CAUSE] (results/trace/2x[GPU]/[date]/). Also reported prefill MFU [MFU]% and decode MBU [MBU]% against the [SKU] datasheet peaks (results/roofline/[date].md). If TensorRT-LLM or Nsight was skipped, drop that clause.
- Built a correctness eval gate (fixed prompts plus a GSM8K subset of [N] items) across [configs actually run: vLLM vs TensorRT-LLM, 7B FP8 vs BF16, TP1 vs TP2]; run-to-run noise was [S]; the written threshold was [T]; the gate reported [PASS or FAIL] (results/eval-gate/[date]/). Compared greedy logprobs for Qwen2.5-7B on H100 vs [L4 or A40]: first divergent token at index [I] (or no token mismatch), attention-backend retry [B], tolerance [TOL] (results/divergence/[date]/).
- M5 only: Re-measured or integrated a weight-only FP8 split-K GEMV for Llama-3.2-3B decode on [L4 or other]: end-to-end [X tok/s] versus built-in FP8 [Y tok/s] ([+/-P%]), cosine [≥ T] (results/plugin/[date].json). Omit this bullet if M5 did not happen.

---

## 10. Glossary

| Term | Plain meaning |
| --- | --- |
| Docker | A tool that packages code and libraries into an image so the same program runs the same way on another machine. |
| Image / container | An image is the packaged snapshot; a container is one running copy of that image. |
| Kubernetes (k8s) | Software that starts, restarts, and exposes servers from a description file. k8s is just the short name. |
| kind or minikube | A small Kubernetes cluster that runs on your laptop, for a free dry run before you pay for machines. |
| k3s | A small Kubernetes you install yourself on ordinary machines. You use it on the two E2E virtual machines. |
| Deployment and Service | Kubernetes description files: a Deployment says what to run and how many copies; a Service makes those copies reachable. |
| NVIDIA device plugin | A small add-on that tells Kubernetes which machines have GPUs, so it can place the serving program on a GPU machine. |
| Slurm | A job queue used on GPU clusters and supercomputers. You submit a script and it runs when a machine is free. |
| sbatch | The usual command that hands a job script to Slurm. |
| vLLM | A popular open-source program for serving large language models quickly, including on more than one GPU. |
| TensorRT-LLM | NVIDIA’s own program for serving large language models, built on their TensorRT compiler. You already used TensorRT at work; this is the LLM-serving product. |
| Triton Inference Server | NVIDIA’s general server for running models behind a standard HTTP or gRPC interface. In this plan it is optional. |
| NCCL | A library that GPUs use to exchange data with each other while they work on one model. |
| Tensor parallelism (TP) | Splitting each layer’s weights across two or more GPUs so they share the work. TP=2 means two GPUs. |
| Intra-node | On one machine with two GPUs, not across two separate machines. |
| Multi-node / Ethernet | Across two machines, talking over a normal network rather than a special GPU interconnect. |
| H100, A100, A40, L4 | NVIDIA data-centre GPUs. H100 80GB is the current industry workhorse; A100 80GB is the previous generation; A40 has 48GB; L4 has 24GB. |
| FP8 and BF16 | Number formats for model weights. BF16 uses 2 bytes per number; FP8 uses 1 byte, so the same model takes about half the memory. |
| Mixture of experts (MoE) | A model design with several expert networks, of which only a few run for each word. Mixtral is one of these. All experts still have to sit in memory. |
| KV cache | The working memory a serving program keeps for the conversation so far. It grows with longer questions and more users at once. |
| Continuous batching | Adding a new user’s request into the current GPU batch as soon as another request finishes, instead of waiting for the whole batch to finish. |
| OpenAI-compatible endpoint | A web address that accepts the same style of chat request that many OpenAI-style clients already know how to send. |
| TTFT | Time to first token: how long until the first word (or word-piece) appears. |
| TPOT | Time per output token: how long each later word takes, once the first one has appeared. |
| p50 and p99 | The median time, and the time that 99% of requests are faster than. p99 is the slow tail, which users notice. |
| Throughput (tok/s) | How many word-pieces the server produces per second, across all requests. |
| $/1M tokens | What it costs to produce one million word-pieces, using the GPU rental rate you actually paid. |
| Harness | Your own small program that sends the same questions to each server and records the same metrics. |
| Stand-in | A tiny CPU server, used only on the laptop, that speaks the same HTTP API so you can test the harness without a big model. |
| TIR / E2E Cloud VM | E2E Networks machines in India. You need a full Linux machine with root and SSH, not a container job or a managed endpoint. |
| WSL2 | Windows Subsystem for Linux: a Linux environment on the Windows laptop. In this project it must live on the D: drive and stay near a 10 GB RAM cap. |
| Queue wait | How long a request sits before the server starts work on it. |
| Prefill / decode | Prefill is the server reading the prompt; decode is writing the reply, one word-piece at a time. |
| Nsight Systems (Nsight) | NVIDIA’s profiler. It draws a timeline of what the CPU and GPU were doing. Use it only on the rented GPU machine, for a short capture. |
| lm-evaluation-harness (lm-eval) | A standard toolkit that scores a model on fixed exam-style sets. You use a small GSM8K slice, not the whole public leaderboard. |
| GSM8K | A set of grade-school math word problems, used here only as a small, repeatable correctness check. |
| Roofline | A chart of how close you came to the GPU’s theoretical math limit and memory-bandwidth limit. |
| MFU | Model FLOPs utilization: achieved math as a percentage of the card’s peak math rate. |
| MBU | Memory bandwidth utilization: achieved memory traffic as a percentage of the card’s peak bandwidth. |
| logprob | The logarithm of the probability the model assigned to a token. |
| Greedy decoding | Always pick the highest-probability next token, so a run can be compared fairly. |
| Attention backend | The library used to compute attention (for example FlashAttention or xFormers). Switching it can help isolate a numerical bug. |
| Prometheus | A common tool that scrapes and stores numbers from a `/metrics` page. |
| HPA | Horizontal Pod Autoscaler: Kubernetes’ built-in way to add or remove copies of a server from a metric. |
| KEDA | Kubernetes Event-Driven Autoscaling: an add-on that can scale from many metric sources, including a Prometheus query. |
| Knee | The point on a latency-versus-cost curve where spending more barely helps the slow tail, or where cutting cost makes p99 jump. |
