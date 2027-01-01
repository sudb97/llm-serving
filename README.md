# llm-serving

Personal project: serve large language models the way a small data-centre setup would, and keep every measured number in `results/`.

Two paid phases come later, and only after an explicit yes:

- **Phase A.** One machine with two GPUs. Tensor-parallel vLLM and TensorRT-LLM, plus intra-node NCCL.
- **Phase B.** Two full Linux VMs. k3s, Slurm, and multi-node NCCL over Ethernet.

No invented numbers. A CV line waits until the matching file under `results/` exists.

Do not pull vLLM, TensorRT-LLM, CUDA, or Triton images on this laptop. Local work uses the CPU stand-in on `python:3.12-slim`.

## 2× H100 SXM benchmark

Full write-up: [docs/h100-benchmark-report.md](docs/h100-benchmark-report.md). The 7B rehearsals that fixed the clocks and cache settings: [docs/rehearsal-experiments.md](docs/rehearsal-experiments.md). Interactive explorer: [Interactive vLLM Memory & Architecture Explorer](https://sudb97.github.io/llm-serving/).

Both engines served `RedHatAI/Qwen2.5-72B-Instruct-FP8-dynamic` at revision `4d9910ef10cf92b072dad8ce7c2a2929fac4fe0f`, tensor parallel size 2, on 2× H100 80GB HBM3. TensorRT-LLM 1.3.0 and vLLM 0.34.0. Timings were taken inside the pod at `127.0.0.1:8000`.

**Configs.** Chunked prefill stayed on.

| Config | KV | Memory | Prefix | Used for |
| --- | --- | --- | --- | --- |
| A | BF16 | 0.90 | off | Baseline latency, KV sweep, prefix off, Exp 5 BF16 |
| B | FP8 | 0.90 | off | FP8 KV capacity and Exp 5 FP8 |
| C | FP8 | 0.95 | off | Extra KV headroom |
| D | BF16 | 0.90 | on | Prefix caching |
| E | FP8 | 0.95 | on | Combined tuned headline |

Startup KV tokens, from the raw logs (the TensorRT-LLM summary table printed 34/35 because a regex matched GiB, not the token count): TensorRT-LLM 222,848 / 446,496 / 471,296; vLLM 214,016 / 428,032 / 479,232 for A / B / C.

**Highlights.** On Config A, vLLM was faster than TensorRT-LLM in the Exp 1 baseline. High concurrency on Config A filled the BF16 KV pool: vLLM preempted, TensorRT-LLM queued, and TensorRT-LLM A2-c96 dropped to 710.8 tok/s. FP8 KV roughly doubled the token pool and removed those vLLM preemptions. Prefix caching, hit rate 0.941, cut TTFT and left concurrency-1 TPOT essentially unchanged. Combined Config E at concurrency 128 reached 3899.2 tok/s on TensorRT-LLM and 3942.2 tok/s on vLLM, against 662.1 and 1290.0 on Config A.

![Exp 4 Config E versus Config A](docs/assets/exp4_headline_e_vs_a.png)

**Expected vs achieved.** The 7B rehearsal said prefix caching should move TTFT and hit rate, and should leave concurrency-1 TPOT alone. This run measured that. It said FP8 KV should be judged from the capacity sweep. FP8 KV doubled the pool and lifted Exp 2 concurrency-128 output. It said 0.95 memory is optional headroom. On this 2048/512 shape, FP8 at 0.90 already cleared the Config A preemptions; 0.95 added little throughput past that.

**Exp 5.** NIAH stayed 20/20 on both precisions and both engines. GSM8K `openai/gsm8k:test[0:50]` moved in opposite directions: TensorRT-LLM 46/50 BF16 vs 48/50 FP8, vLLM 47/50 vs 44/50, combined 93/100 vs 92/100. Mean |Δlogprob| was 0.00927 on TensorRT-LLM and 0.01179 on vLLM. Greedy exact-string match was 40.0% and 34.3%. Retrieval held. The math slice moved by a few questions on n=50. Logprob drift was small. Exact string match is a harsh check: one early greedy token difference changes the rest of the string.

![Exp 5 FP8 versus BF16 KV accuracy](docs/assets/exp5_fp8_kv_accuracy.png)

**Verdicts.** Use FP8 KV when concurrency fills the BF16 pool. Turn prefix caching on when requests share a long prefix. Config E is the tuned headline on this shared-prefix, 512-token output shape. vLLM Pod 2 hung on the first Config E boot after a `ptxas` Bad address, then resumed from checkpoints and brought Config E up in 75 s. Spend recorded in the structured summary: $17.58 of a $40 cap, balance $51.76 to $34.18.

![Exp 1 baseline](docs/assets/exp1_latency_throughput.png)

![Exp 2 KV saturation](docs/assets/exp2_kv_saturation.png)

![Exp 3 prefix caching](docs/assets/exp3_prefix_caching.png)
