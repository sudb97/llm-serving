# 2× H100 SXM benchmark: vLLM and TensorRT-LLM

This is the paid 2× H100 SXM run. Both engines served the same 72B FP8 checkpoint, tensor parallel size 2, and the same five experiments. Every figure below is copied from the structured summary JSON or from the two pod logs. The on-pod summary tables round some records to one decimal; where that rounding is used, the table is the source. Raw logs are not in this repo.

A later 2 January 2027 vLLM-only run, Exp 6, is added after Exp 5. That run reused Config E and then added CPU KV-cache offloading. Its comparison tables call those two servers A and B. Those labels are not the Config A and Config B rows in the table below.

The earlier 7B rehearsals that fixed the clocks, the load path, and the cache settings are in [rehearsal-experiments.md](rehearsal-experiments.md). Those are not 72B or H100 results.

## How to read the numbers

A request does two kinds of work. **Prefill** reads the whole input and fills the KV cache. **Decode** then produces one output token at a time, rereading that cache.

**TTFT** (time to first token) is the wait until the first output token. The client clock is the mean over the run. The server clock is the `/metrics` mean scraped inside the pod.

**TPOT** (time per output token) is the mean gap between later output tokens. The first token is TTFT, not TPOT. A lower TPOT means decode is faster.

**KV cache** is the GPU memory that holds attention keys and values for tokens already processed. After the weights are placed, leftover GPU memory, up to the memory-utilization flag, becomes a token pool. Startup prints that pool. When the pool fills, new requests wait, and some engines **preempt**: they pause a running request, drop its cache, and later redo the prefill.

**FP8 KV** stores those keys and values in 8-bit instead of the default BF16 (16-bit). The same GPU memory then holds about twice as many tokens. The weights of this checkpoint are already FP8; this knob only changes the cache.

**Prefix caching** keeps KV blocks after a request finishes. A later request that starts with the same tokens can reuse them. Hits and queries are counted separately. The first request that brings a prefix in records queries and no hits.

**Chunked prefill** splits a long prefill into pieces so decode of other requests can run in between. Every config in this run left chunked prefill on.

**Preemption** on vLLM is the `num_preemptions` counter. TensorRT-LLM reports a `pausedPk` gauge instead. The TensorRT-LLM log says that gauge is not the same thing as vLLM's preemption counter. TensorRT-LLM also started with `GUARANTEED_NO_EVICT`: it will not evict a running request to make room.

vLLM is the open serving engine. TensorRT-LLM is NVIDIA's serving stack. Both expose an OpenAI-compatible HTTP server. This run compared them on the same weights and the same client.

## Hardware, software, and how the clocks were taken

| Item | Value |
| --- | --- |
| Provider | RunPod Secure Cloud |
| GPUs | 2× NVIDIA H100 80GB HBM3, 81559 MiB each |
| Driver | 595.112.07 |
| Model | `RedHatAI/Qwen2.5-72B-Instruct-FP8-dynamic` |
| Revision | `4d9910ef10cf92b072dad8ce7c2a2929fac4fe0f` (download used `4d9910ef`) |
| Checkpoint bytes | 75213652864 |
| Tensor parallel | 2 |
| Max sequence / model length | 8192 |
| Max concurrency flag | 256 (`--max_batch_size` / `--max-num-seqs`) |
| TensorRT-LLM | 1.3.0, image `nvcr.io/nvidia/tensorrt-llm/release:1.3.0` |
| vLLM | 0.34.0, image `vllm/vllm-openai:v0.34.0` |
| Measurement | inside the pod at `127.0.0.1:8000`, no proxy |
| TensorRT-LLM metrics path | `/prometheus/metrics` (62 names) |
| vLLM metrics path | `/metrics` (134 names) |
| Client SHA-256 | `05264422463b2ba0b9b504449b6445d656f3a4a1f0cfaf4456bcf787a52e7134` |

Hugging Face download with `HF_XET_HIGH_PERFORMANCE=1` onto local disk: TensorRT-LLM pod 35.9 s at 2095.1 MB/s; vLLM pod 35.2 s at 2136.8 MB/s. `HF_TOKEN` was set; the value was not printed.

Each scored run used a distinct seed. Exp 1 used 2001–2006. Exp 2 used 2007–2010 on A, 2017–2020 on B, 2021–2024 on C. Exp 3 used 2011–2013 on A and 2025–2027 on D. Exp 4 used 2014–2016 on A and 2028–2030 on E. Warm-ups used 3001, 3002, and 4001.

The structured summary records the TensorRT-LLM pod as started 18:16 IST, finished 19:06:09 IST, terminated 19:12 IST, benchmark elapsed 2496 s, failed runs 0. The vLLM pod started 19:17 IST, finished 20:15:45 IST, terminated 20:20 IST. Configs A–D took 1767 s. The first Config E boot hung 1500 s. The resumed Config E leg took 174 s. Restarts during the vLLM bench: 1.

### Configs A–E

Chunked prefill stayed on for every config. TensorRT-LLM prefix caching is `enable_block_reuse`. vLLM used `--enable-prefix-caching` or `--no-enable-prefix-caching`.

| Config | KV dtype | Memory | Prefix | Role |
| --- | --- | --- | --- | --- |
| A | auto (BF16) | 0.90 | off | Baseline: Exp 1, Exp 2, Exp 3 off, Exp 4 baseline, Exp 5 BF16 |
| B | fp8 | 0.90 | off | FP8 KV only: Exp 2, Exp 5 FP8 |
| C | fp8 | 0.95 | off | FP8 KV + 95% VRAM: Exp 2 |
| D | auto (BF16) | 0.90 | on | Prefix caching on: Exp 3 |
| E | fp8 | 0.95 | on | Combined tuned headline: Exp 4 |

TensorRT-LLM flags: `--tp_size 2 --max_seq_len 8192 --max_batch_size 256 --kv_cache_dtype auto|fp8 --kv_cache_free_gpu_memory_fraction 0.90|0.95`. vLLM flags: `--tensor-parallel-size 2 --max-model-len 8192 --max-num-seqs 256 --kv-cache-dtype auto|fp8 --gpu-memory-utilization 0.90|0.95`.

### Startup KV capacity

The TensorRT-LLM summary table printed 34 or 35 tokens. That regex matched `34.00 GiB` / `35.96 GiB` instead of the parenthesized token count. The JSON and the raw `[batchmgr][RANK 0] [MemUsageChange] Allocated X GiB for max tokens in paged KV cache (Y)` lines agree, so the token counts below are those raw-log values.

| Config | TRT-LLM ready (s) | TRT-LLM KV tokens | TRT-LLM KV GiB / GPU | vLLM ready (s) | vLLM KV tokens | vLLM max concurrency at 8192 |
| --- | --- | --- | --- | --- | --- | --- |
| A | 175 | 222,848 | 34.00 | 225 | 214,016 | 26.12x |
| B | 100 | 446,496 | 34.06 | 150 | 428,032 | 52.25x |
| C | 100 | 471,296 | 35.96 | 78 | 479,232 | 58.50x |
| D | 100 | 222,848 | 34.00 | 75 | 214,016 | 26.12x |
| E | 100 | 471,296 | 35.96 | 75 | 479,232 | 58.50x |

FP8 KV roughly doubled the token pool on both engines. Raising memory from 0.90 to 0.95 grew it further. Prefix caching did not change the pool size.

## Exp 1 — baseline latency and throughput

Config A. Unique random prompts, prefix caching off. Output length 128. Single-user rows change the input length. The concurrency rows keep input 1024.

![Exp 1 baseline latency and throughput](assets/exp1_latency_throughput.png)

| Run | Engine | Seed | Conc. | In | n | TTFT mean / p99 (ms) | TPOT mean (ms) | Out tok/s | Server TTFT (ms) | Queue (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1-c1-in128 | TRT-LLM | 2001 | 1 | 128 | 16 | 160.4 / 181.4 | 20.3 | 46.6 | 87.3 | 2.3 |
| A1-c1-in128 | vLLM | 2001 | 1 | 128 | 16 | 31.4 / 45.9 | 16.6 | 59.7 | 27.4 | 0.0 |
| A1-c1-in1024 | TRT-LLM | 2002 | 1 | 1024 | 16 | 173.2 / 184.7 | 20.3 | 46.4 | 103.1 | 2.6 |
| A1-c1-in1024 | vLLM | 2002 | 1 | 1024 | 16 | 94.8 / 101.9 | 16.8 | 57.6 | 88.8 | 0.0 |
| A1-c1-in4096 | TRT-LLM | 2003 | 1 | 4096 | 8 | 465.8 / 493.1 | 21.0 | 40.9 | 398.8 | 3.5 |
| A1-c1-in4096 | vLLM | 2003 | 1 | 4096 | 8 | 367.5 / 373.6 | 16.9 | 51.0 | 354.3 | 0.0 |
| A1-c8-in1024 | TRT-LLM | 2004 | 8 | 1024 | 32 | 725.5 / 821.0 | 22.3 | 286.9 | 702.1 | 66.8 |
| A1-c8-in1024 | vLLM | 2004 | 8 | 1024 | 32 | 703.6 / 819.9 | 18.2 | 339.7 | 681.8 | 51.8 |
| A1-c32-in1024 | TRT-LLM | 2005 | 32 | 1024 | 64 | 2208.5 / 3099.6 | 31.4 | 659.2 | 2145.4 | 829.2 |
| A1-c32-in1024 | vLLM | 2005 | 32 | 1024 | 64 | 1648.7 / 2756.8 | 28.9 | 764.4 | 1607.6 | 487.8 |
| A1-c64-in1024 | TRT-LLM | 2006 | 64 | 1024 | 128 | 3033.4 / 6200.1 | 53.3 | 828.9 | 2964.1 | 1452.7 |
| A1-c64-in1024 | vLLM | 2006 | 64 | 1024 | 128 | 2552.8 / 5297.3 | 43.8 | 1002.1 | 2487.7 | 1236.8 |

Every row completed with 0 failed requests. At concurrency 1, lengthening the input is what moved TTFT. TPOT stayed near 20.3 ms on TensorRT-LLM and 16.6–16.9 ms on vLLM. Decode did not pay the prefill again. Raising concurrency raised output tokens per second and also raised TTFT, because requests queued. On this baseline, vLLM was faster on both TTFT and TPOT, and produced more output tokens per second at every concurrency in the table.

## Exp 2 — KV saturation and the preemption cliff

Configs A, B, and C. Prefix caching off. Input 2048, output 512. Concurrency 32, 64, 96, 128. Prompt counts 64, 128, 192, 256.

![Exp 2 KV saturation](assets/exp2_kv_saturation.png)

The Exp 2 chart labels TensorRT-LLM A2-c96 as a wave cliff at 792 tok/s. That run sent 192 prompts at concurrency 96, so the client ran two waves of 96. Mean output throughput fell from 1113.3 tok/s at concurrency 64 to 710.8 tok/s at 96, while peak KV reached 98.8% and paused peak stayed 0. Mean TTFT p99 was 62404.7 ms. The same shape on vLLM Config A filled the cache to 100% and recorded 28 preemptions.

| Run | Engine | Seed | Conc. | TTFT mean / p99 (ms) | TPOT (ms) | Out tok/s | Peak KV % | Peak wait | Preempt / paused |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A2-c32 | TRT-LLM | 2007 | 32 | 3947.5 / 6321.2 | 31.5 | 816.8 | 35.6 | 31 | 0 |
| A2-c64 | TRT-LLM | 2008 | 64 | 5060.0 / 12663.5 | 47.1 | 1113.3 | 72.4 | 7 | 0 |
| A2-c96 | TRT-LLM | 2009 | 96 | 11020.0 / 62404.7 | 103.5 | 710.8 | 98.8 | 4 | 0 |
| A2-c128 | TRT-LLM | 2010 | 128 | 25620.1 / 68697.2 | 110.6 | 719.1 | 98.8 | 4 | 0 |
| B2-c32 | TRT-LLM | 2017 | 32 | 3750.4 / 6040.0 | 26.9 | 933.7 | 17.8 | 27 | 0 |
| B2-c64 | TRT-LLM | 2018 | 64 | 4964.9 / 12186.4 | 39.9 | 1283.7 | 36.1 | 4 | 0 |
| B2-c96 | TRT-LLM | 2019 | 96 | 6435.6 / 18272.7 | 108.3 | 791.9 | — | — | — |
| B2-c128 | TRT-LLM | 2020 | 128 | 8085.9 / 24451.8 | 65.0 | 1567.4 | — | — | — |
| C2-c32 | TRT-LLM | 2021 | 32 | 3743.6 / 6034.9 | 26.9 | 935.1 | 16.8 | 0 | 0 |
| C2-c64 | TRT-LLM | 2022 | 64 | 4846.4 / 12138.3 | 40.1 | 1285.6 | 34.2 | 7 | 0 |
| C2-c96 | TRT-LLM | 2023 | 96 | 6207.9 / 18413.4 | 108.8 | 791.4 | 51.6 | 4 | 0 |
| C2-c128 | TRT-LLM | 2024 | 128 | 8001.7 / 24438.8 | 65.7 | 1557.6 | 69.0 | 7 | 0 |
| A2-c32 | vLLM | 2007 | 32 | 2640.7 / 5431.8 | 27.7 | 965.1 | 38.3 | 27 | 0 |
| A2-c64 | vLLM | 2008 | 64 | 4154.1 / 10693.7 | 38.4 | 1356.5 | 76.6 | 59 | 0 |
| A2-c96 | vLLM | 2009 | 96 | 6311.9 / 16050.6 | 55.4 | 1261.7 | 100 | 87 | 28 |
| A2-c128 | vLLM | 2010 | 128 | 14661.8 / 39939.9 | 57.3 | 1363.8 | 100 | 119 | 38 |
| B2-c32 | vLLM | 2017 | 32 | 2501.7 / 5433.0 | 26.7 | 1012.1 | 19.1 | 27 | 0 |
| B2-c64 | vLLM | 2018 | 64 | 4165.2 / 10727.6 | 36.1 | 1441.0 | 38.3 | 59 | 0 |
| B2-c96 | vLLM | 2019 | 96 | 5473.4 / 16084.9 | 47.8 | 1636.0 | 57.4 | 87 | 0 |
| B2-c128 | vLLM | 2020 | 128 | 6941.7 / 21478.8 | 58.2 | 1774.8 | 76.6 | 119 | 0 |
| C2-c32 | vLLM | 2021 | 32 | 2562.9 / 5434.5 | 26.5 | 1014.7 | 17.1 | 27 | 0 |
| C2-c64 | vLLM | 2022 | 64 | 4183.1 / 10756.7 | 36.1 | 1441.3 | 34.2 | 59 | 0 |
| C2-c96 | vLLM | 2023 | 96 | 5548.9 / 16128.9 | 47.3 | 1644.0 | 51.3 | 87 | 0 |
| C2-c128 | vLLM | 2024 | 128 | 6927.2 / 21456.5 | 58.2 | 1776.2 | 68.4 | 119 | 0 |

A dash means the log recorded that field as missing. TensorRT-LLM B2-c96 and B2-c128 have no peak KV, wait, or paused values. TensorRT-LLM paused peak was 0 on every row that recorded it.

On Config A, vLLM hit 100% KV at concurrency 96 and 128 and preempted 28 and 38 times. Output throughput dipped from 1356.5 tok/s at 64 to 1261.7 at 96. Config B (FP8 KV, same 0.90 memory) kept peak KV at 57.4% and 76.6%, recorded 0 preemptions, and raised concurrency-128 output to 1774.8 tok/s. Config C added a little more pool (479,232 tokens) and similar throughput: 1776.2 tok/s at concurrency 128.

TensorRT-LLM Config A did not preempt. It queued. At concurrency 96 and 128 the cache sat at 98.8%, TPOT rose above 100 ms, and output throughput stayed near 711–719 tok/s. FP8 KV (B and C) kept the cache off that ceiling at the recorded peaks and lifted concurrency-128 output to 1567.4 and 1557.6 tok/s. B2-c96 still showed a throughput dip (1283.7 tok/s at 64, 791.9 at 96) even though the later B2-c128 recovered to 1567.4. The missing B2-c96 peak-KV sample is why that dip cannot be pinned on a recorded cache percentage.

## Exp 3 — prefix caching

Shared prefix prompts: 2176 input tokens (the logs describe the headline shape as shared ~2048 + ~128 unique), 64 output tokens. Config A is prefix off. Config D is prefix on. Both use BF16 KV and 0.90 memory.

![Exp 3 prefix caching](assets/exp3_prefix_caching.png)

Warm-up was two sequential copies of the same 2176-token prompt.

| Engine | Server | Request | Client TTFT (ms) | Cached tokens | Queries |
| --- | --- | --- | --- | --- | --- |
| TRT-LLM | A, prefix off | 1 | 267.1 | 0 | 2176 |
| TRT-LLM | A, prefix off | 2 | 264.2 | 0 | 2176 |
| TRT-LLM | D, prefix on | 1 | 273.4 | 0 | 2176 |
| TRT-LLM | D, prefix on | 2 | 96.4 | 2048 | 2176 |
| vLLM | A, prefix off | 1 | 227.2 | 0 | 0 |
| vLLM | A, prefix off | 2 | 231.0 | 0 | 0 |
| vLLM | D, prefix on | 1 | 235.2 | 0 | 2176 |
| vLLM | D, prefix on | 2 | 40.2 | 2048 | 2176 |

With caching off, request 2 paid a full prefill again. With caching on, request 1 filled the cache and request 2 reused 2048 of 2176 tokens (hit rate 0.941). vLLM with prefix caching off recorded 0 queries, because the feature was off.

Steady state:

| Run | Engine | Seed | Conc. | n | TTFT mean / p99 (ms) | TPOT (ms) | Out tok/s | Hit rate | Peak KV % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A3-c1 | TRT-LLM | 2011 | 1 | 10 | 291.9 / 299.8 | 20.4 | 40.6 | 0 | 0.0 |
| D3-c1 | TRT-LLM | 2025 | 1 | 10 | 124.8 / 133.7 | 20.4 | 45.5 | 0.941 | 0.0 |
| A3-c8 | TRT-LLM | 2012 | 8 | 24 | 1421.8 / 1705.1 | 26.6 | 164.9 | 0 | 7.0 |
| D3-c8 | TRT-LLM | 2026 | 8 | 24 | 217.6 / 277.8 | 22.4 | 313.5 | 0.941 | 1.5 |
| A3-c32 | TRT-LLM | 2013 | 32 | 64 | 3655.3 / 6704.2 | 74.6 | 243.6 | 0 | 31.2 |
| D3-c32 | TRT-LLM | 2027 | 32 | 64 | 531.2 / 610.2 | 26.8 | 914.0 | 0.941 | 3.6 |
| A3-c1 | vLLM | 2011 | 1 | 10 | 224.1 / 230.8 | 16.3 | 51.0 | — | 1.0 |
| D3-c1 | vLLM | 2025 | 1 | 10 | 36.1 / 40.8 | 16.7 | 58.7 | 0.941 | 1.0 |
| A3-c8 | vLLM | 2012 | 8 | 24 | 1043.7 / 1612.9 | 26.4 | 188.0 | — | 8.4 |
| D3-c8 | vLLM | 2026 | 8 | 24 | 152.6 / 198.8 | 17.9 | 396.1 | 0.941 | 1.7 |
| A3-c32 | vLLM | 2013 | 32 | 64 | 2720.3 / 5590.5 | 68.3 | 289.3 | — | 33.5 |
| D3-c32 | vLLM | 2027 | 32 | 64 | 412.0 / 569.9 | 21.4 | 1147.7 | 0.941 | 3.8 |

At concurrency 1, TensorRT-LLM TPOT stayed 20.4 ms with caching off and on. vLLM TPOT was 16.3 ms off and 16.7 ms on. Prefix caching did not change single-stream decode in any useful way. It changed prefill: TensorRT-LLM mean TTFT 291.9 ms to 124.8 ms, vLLM 224.1 ms to 36.1 ms. At concurrency 32 the same reuse also cut queueing: TensorRT-LLM TTFT 3655.3 ms to 531.2 ms and output 243.6 to 914.0 tok/s; vLLM TTFT 2720.3 ms to 412.0 ms and output 289.3 to 1147.7 tok/s. Peak KV fell because reused prefix tokens were not stored again as new unique cache.

## Exp 4 — Config E versus Config A

Headline shape: shared ~2048 + ~128 unique, 512 output tokens. Config A is BF16 KV, 0.90 memory, prefix off. Config E is FP8 KV, 0.95 memory, prefix on.

![Exp 4 Config E versus Config A](assets/exp4_headline_e_vs_a.png)

| Run | Engine | Seed | Conc. | n | TTFT mean / p99 (ms) | TPOT (ms) | Out tok/s | Peak KV % | Preempt / paused | Hit rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A4-c32 | TRT-LLM | 2014 | 32 | 64 | 4125.5 / 6732.0 | 32.3 | 793.6 | 37.4 | 0 | 0 |
| A4-c64 | TRT-LLM | 2015 | 64 | 128 | 5294.6 / 13613.2 | 49.2 | 1070.2 | 76.0 | 0 | 0 |
| A4-c128 | TRT-LLM | 2016 | 128 | 256 | 30326.0 / 70897.3 | 109.3 | 662.1 | — | — | 0 |
| E4-c32 | TRT-LLM | 2028 | 32 | 64 | 497.1 / 562.9 | 21.6 | 1416.6 | 4.6 | 0 | 0.941 |
| E4-c64 | TRT-LLM | 2029 | 64 | 128 | 933.7 / 1029.8 | 23.8 | 2489.2 | 9.0 | 0 | 0.941 |
| E4-c128 | TRT-LLM | 2030 | 128 | 256 | 1500.1 / 1837.2 | 29.8 | 3899.2 | 17.7 | 0 | 0.941 |
| A4-c32 | vLLM | 2014 | 32 | 64 | 2739.2 / 5579.0 | 28.0 | 957.8 | 40.2 | 0 | — |
| A4-c64 | vLLM | 2015 | 64 | 128 | 4308.0 / 11413.4 | 40.3 | 1310.0 | 80.4 | 0 | — |
| A4-c128 | vLLM | 2016 | 128 | 256 | 16250.9 / 41049.3 | 57.8 | 1290.0 | 100 | 36 | — |
| E4-c32 | vLLM | 2028 | 32 | 64 | 425.5 / 568.5 | 20.9 | 1470.2 | 4.7 | 0 | 0.941 |
| E4-c64 | vLLM | 2029 | 64 | 128 | 648.4 / 909.9 | 23.5 | 2582.8 | 9.0 | 0 | 0.941 |
| E4-c128 | vLLM | 2030 | 128 | 256 | 1180.5 / 1779.4 | 30.1 | 3942.2 | 17.5 | 0 | 0.941 |

The on-pod headline table prints these Config A → E ratios:

| Engine | Conc. | TTFT speedup | A out tok/s | E out tok/s | Throughput ratio |
| --- | --- | --- | --- | --- | --- |
| TRT-LLM | 32 | 8.30x | 793.6 | 1416.6 | 1.79x |
| TRT-LLM | 64 | 5.67x | 1070.2 | 2489.2 | 2.33x |
| TRT-LLM | 128 | 20.22x | 662.1 | 3899.2 | 5.89x |
| vLLM | 32 | 6.44x | 957.8 | 1470.2 | 1.53x |
| vLLM | 64 | 6.64x | 1310.0 | 2582.8 | 1.97x |
| vLLM | 128 | 13.77x | 1290.0 | 3942.2 | 3.06x |

Config A at concurrency 128 is the expensive row: TensorRT-LLM mean TTFT 30326.0 ms and 662.1 tok/s; vLLM 16250.9 ms, 1290.0 tok/s, peak KV 100%, 36 preemptions. Config E kept peak KV at 17.7% and 17.5%, hit rate 0.941, 0 preemptions, and output 3899.2 and 3942.2 tok/s. At that concurrency the two engines landed close together on the tuned config. The large TTFT ratios are mostly prefix reuse plus a cache that no longer sat on the ceiling.

## Exp 5 — FP8 KV versus BF16 KV accuracy

Config A is BF16 KV. Config B is FP8 KV. Decoding was greedy, concurrency 12. NIAH is 20 questions, about 4.5k–5.5k token filler, depths 10% through 90%. GSM8K is `openai/gsm8k:test[0:50]`.

![Exp 5 FP8 versus BF16 KV accuracy](assets/exp5_fp8_kv_accuracy.png)

| Check | TRT-LLM BF16 | TRT-LLM FP8 | vLLM BF16 | vLLM FP8 |
| --- | --- | --- | --- | --- |
| NIAH | 20/20 | 20/20 | 20/20 | 20/20 |
| NIAH by depth | 4/4 at 10, 30, 50, 70, 90 | same | same | same |
| GSM8K | 46/50 (92.0%) | 48/50 (96.0%) | 47/50 (94.0%) | 44/50 (88.0%) |
| Combined NIAH | 40/40 | 40/40 | | |
| Combined GSM8K | 93/100 | 92/100 | | |
| Greedy exact string match | 28/70 = 40.0% | | 24/70 = 34.3% | |
| Token agreement | 32.2% (5156/16007) | | 27.9% (4535/16279) | |
| Mean \|Δlogprob\| | 0.00927 | | 0.01179 | |
| p95 \|Δlogprob\| | 0.06137 | | 0.07449 | |

NIAH stayed 20/20 on both precisions and both engines. Retrieval of a needle in a long filler was preserved.

GSM8K moved in opposite directions on this 50-question slice. TensorRT-LLM went from 46/50 to 48/50. vLLM went from 47/50 to 44/50. Combined, 93/100 versus 92/100. A one-question combined change on n=100, and a 2- or 3-question change on n=50, is a small-sample swing. It is not a measured collapse of math accuracy.

Mean absolute logprob drift on the tokens that still agreed was 0.00927 on TensorRT-LLM and 0.01179 on vLLM. That is a small shift in the probability of the same token.

Greedy exact-string match was 40.0% and 34.3%. The log defines token agreement as the identical greedy prefix, stopping at the first divergence. Once two greedy strings disagree on an early token, the rest of the string usually differs even when later probabilities stay close. The exact-match rate is therefore a harsh string check, not a second accuracy score. The NIAH, GSM8K, and logprob rows are the accuracy evidence.

## Exp 6 — multi-turn chat and CPU KV-cache offloading

This is a later vLLM-only run on 2 January 2027. It is not a repeat of Exp 1–5. The earlier Config A baseline was BF16 KV, 0.90 memory, prefix caching off. In this experiment the on-pod tables reuse the letters A and B for a different pair:

- **A** is Config E GPU-only: FP8 KV, `--gpu-memory-utilization 0.95`, prefix caching on, chunked prefill on. Startup logged 36.56 GiB KV per GPU, 7,488 blocks, and 479,232 tokens.
- **B** is that same Config E server plus native vLLM CPU KV-cache offloading: `--kv-offloading-backend native --kv-offloading-size 160`.

A reader comparing this section with Exp 4 should treat A here as Config E, not as the earlier baseline.

### What CPU KV offloading does

The GPU KV pool is the fast working memory for live conversations. When that pool fills, a GPU-only server has to drop old blocks. The next turn of the same conversation then rebuilds those blocks with another prefill, which raises TTFT.

CPU offloading copies KV blocks into a host RAM buffer. If a later turn needs a prefix that is no longer on the GPU, vLLM can copy those blocks back instead of recomputing them. The copy is slower than reading GPU memory, and faster than prefilling thousands of tokens again. Turn 1 has nothing useful to reload yet, so the two servers should look similar there. Turns 2–4 are where a host hit can skip a rebuild.

The log does not record a separate “host hits” counter. It records **B cached tokens (device / host)** and the CPU↔GPU transfer volume and bandwidth.

### Hardware, software, and clocks for this run

Every figure in this section is copied from the 2 January 2027 pod log. That log is not in this repo.

| Item | Value in the log |
| --- | --- |
| GPUs | 2× NVIDIA H100 80GB HBM3, 81559 MiB each, 0 MiB used at the start |
| Driver | 595.112.13 |
| Host CPUs | 224 (`nproc`) |
| Host RAM | `free -g` total 1511 GiB; `/proc/meminfo` MemTotal 1584914124 kB (1511.49 GiB) |
| Container RAM limit | `/sys/fs/cgroup/memory/memory.limit_in_bytes`: 430999998464; script line: effective RAM limit=401.4 GiB |
| vLLM | 0.34.0 |
| Model | `RedHatAI/Qwen2.5-72B-Instruct-FP8-dynamic`, download `--revision 4d9910ef` |
| Tensor parallel / length / sequences | 2 / 8192 / 256 |
| Download | `HF_XET_HIGH_PERFORMANCE=1`, 33.0 s, rc=0 |
| Start / comparison | 09:25:26Z start marker; comparison printed at 09:51:45Z (`+1578s`) |

The log does not name the cloud region, does not print the full 40-character revision, and does not print a dollar cost or an hourly rate.

`HF_TOKEN` was set; the value was not printed.

### Servers

Config E GPU-only started with:

```
vllm serve /root/models/qwen72b-fp8 --served-model-name qwen72b --tensor-parallel-size 2 --max-model-len 8192 --max-num-seqs 256 --kv-cache-dtype fp8 --gpu-memory-utilization 0.95 --enable-prefix-caching --enable-chunked-prefill --port 8000
```

It was ready in 204.0 s. Both workers logged `Available KV cache memory: 38.34 GiB` and `7488 KV cache blocks (36.56 GiB)`. EngineCore logged `GPU KV cache size: 479,232 tokens, Maximum concurrency for 8,192 tokens per request: 58.50x`. Smoke TTFT was 49.697 ms, with 134 metric names.

Config E + CPU offload added `--kv-offloading-backend native --kv-offloading-size 160`. The script printed `SAFE_OFFLOAD_GIB=160`. The server was ready in 198.0 s and logged the same 36.56 GiB / 479,232-token GPU pool. Workers created `OffloadingConnector` and `CPUOffloadingSpec`, and a shared mmap file of 171.80 GB. Smoke TTFT was 42.405 ms, with 151 metric names.

36.56 GiB on each of two GPUs is 73.12 GiB if those two logged pools are added. The log itself prints 36.56 GiB per GPU and 479,232 tokens for the pair. 171.80 GB is the decimal size of a 160 GiB buffer.

### Workload the log actually records

Each server ran three regimes, four turns each. The same `seed_base` was used for A and B in a regime: 10000, 20000, and 30000. Each regime printed `no cache flush; distinct regime seeds isolate prefixes`.

| Regime | Users | Concurrency | Seed base |
| --- | --- | --- | --- |
| R1_control_64u_c16 | 64 | 16 | 10000 |
| R2_overflow_160u_c16 | 160 | 16 | 20000 |
| R3_highload_180u_c32 | 180 | 32 | 30000 |

The log does not print per-turn input lengths, output length, or the words “wave-scheduled”.

Every turn line is `ok N/N`. Two servers × (64+160+180) users × 4 turns = 3,232 requests, all completed. `[LAST_STATE] exit_code=0; completed=6/6`. Each server started once and was stopped after its three regimes. The log records no restart.

### How to read the turn lines

Each turn line prints wall seconds, TTFT mean / p50 / p95 / p99 in milliseconds, TPOT mean, and output tok/s. The comparison tables then aggregate turns 2–4. Latency speedup is A/B. Throughput speedup is B/A.

Turn 1 is the cold start of each conversation. Turns 2–4 reuse earlier tokens if the cache still holds them.

### Turn 1 median TTFT

The comparison table prints Turn 1 TTFT p50:

| Regime | A p50 (ms) | B p50 (ms) |
| --- | --- | --- |
| R1 | 1940.67 | 1957.88 |
| R2 | 1803.52 | 1781.14 |
| R3 | 2024.52 | 2028.66 |

Those three pairs sit close together. Offloading did not change the first-turn wait in any large way.

### Per-turn results, Config E GPU-only (this run’s A)

| Regime | Turn | ok | Wall (s) | TTFT mean / p50 / p95 / p99 (ms) | TPOT mean (ms) | Out tok/s |
| --- | --- | --- | --- | --- | --- | --- |
| R1 | 1 | 64/64 | 26.21 | 1890.24 / 1940.67 / 3617.15 / 4108.82 | 36.59 | 312.58 |
| R1 | 2 | 64/64 | 12.67 | 730.61 / 802.34 / 875.71 / 876.67 | 19.14 | 646.69 |
| R1 | 3 | 64/64 | 12.81 | 698.71 / 835.16 / 930.79 / 931.34 | 19.66 | 639.46 |
| R1 | 4 | 64/64 | 12.88 | 698.77 / 828.16 / 951.31 / 953.19 | 19.79 | 636.10 |
| R2 | 1 | 160/160 | 67.49 | 1709.25 / 1803.52 / 2712.30 / 3829.97 | 39.59 | 303.47 |
| R2 | 2 | 160/160 | 77.40 | 1908.18 / 2111.36 / 3032.56 / 4558.00 | 45.82 | 264.59 |
| R2 | 3 | 160/160 | 79.80 | 1850.30 / 1772.91 / 3130.16 / 5280.49 | 48.18 | 256.63 |
| R2 | 4 | 160/160 | 88.61 | 1961.93 / 2018.44 / 3212.06 / 5902.01 | 54.24 | 231.12 |
| R3 | 1 | 180/180 | 63.25 | 2391.41 / 2024.52 / 6296.05 / 7733.92 | 68.00 | 364.27 |
| R3 | 2 | 180/180 | 73.37 | 2578.46 / 2098.84 / 7097.11 / 9178.36 | 80.71 | 314.02 |
| R3 | 3 | 180/180 | 77.88 | 2803.73 / 2063.57 / 8483.36 / 10610.27 | 85.22 | 295.86 |
| R3 | 4 | 180/180 | 88.04 | 2969.03 / 2160.50 / 9295.97 / 12036.47 | 97.75 | 261.69 |

On R1, later turns stayed near 800 ms median TTFT and about 640 output tok/s. On R2 and R3, later-turn TTFT and TPOT rose and output tok/s fell. That is the GPU-only overflow shape: later turns no longer found their earlier KV on the GPU.

### Per-turn results, Config E + CPU offload (this run’s B)

| Regime | Turn | ok | Wall (s) | TTFT mean / p50 / p95 / p99 (ms) | TPOT mean (ms) | Out tok/s |
| --- | --- | --- | --- | --- | --- | --- |
| R1 | 1 | 64/64 | 26.07 | 1918.66 / 1957.88 / 3629.41 / 4141.48 | 36.06 | 314.24 |
| R1 | 2 | 64/64 | 12.57 | 668.94 / 795.95 / 898.87 / 900.07 | 19.43 | 651.51 |
| R1 | 3 | 64/64 | 12.78 | 687.88 / 835.32 / 908.54 / 909.69 | 19.70 | 640.95 |
| R1 | 4 | 64/64 | 12.98 | 753.51 / 879.84 / 922.96 / 923.88 | 19.57 | 631.27 |
| R2 | 1 | 160/160 | 67.61 | 1662.32 / 1781.14 / 2674.57 / 3829.26 | 40.06 | 302.92 |
| R2 | 2 | 160/160 | 33.39 | 691.16 / 711.55 / 1016.06 / 1018.23 | 20.77 | 613.41 |
| R2 | 3 | 160/160 | 32.99 | 703.60 / 757.45 / 1018.88 / 1021.26 | 20.37 | 620.81 |
| R2 | 4 | 160/160 | 34.49 | 734.90 / 820.88 / 1077.24 / 1079.56 | 21.19 | 593.82 |
| R3 | 1 | 180/180 | 63.29 | 2392.66 / 2028.66 / 6295.08 / 7736.42 | 68.05 | 364.01 |
| R3 | 2 | 180/180 | 27.11 | 1326.41 / 1508.38 / 1909.71 / 1915.89 | 25.45 | 849.79 |
| R3 | 3 | 180/180 | 27.08 | 1307.33 / 1668.37 / 1859.25 / 1883.87 | 25.48 | 850.75 |
| R3 | 4 | 180/180 | 28.11 | 1380.58 / 1539.27 / 1946.62 / 1956.11 | 26.34 | 819.54 |

On R1, B stayed close to A. On R2 and R3, later-turn wall time, TTFT, and TPOT dropped, and output tok/s rose.

### Comparison tables from the log

![Exp 6 later-turn TTFT, output throughput, and TPOT](assets/exp6_multiturn_offload.png)

| Regime | Turns 2–4 TTFT p50 ms (A → B) | Speedup | p95 ms (A → B) | Speedup | p99 ms (A → B) | Speedup | Output tok/s (A → B) | Speedup | B cached tokens (device / host) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R1_control_64u_c16 | 818.46 → 835.50 | 0.98x | 947.70 → 920.60 | 1.03x | 951.64 → 923.32 | 1.03x | 640.72 → 641.14 | 1.00x | 688128 / 0 |
| R2_overflow_160u_c16 | 2037.14 → 762.53 | 2.67x | 3100.71 → 1052.99 | 2.94x | 5283.74 → 1078.08 | 4.90x | 249.94 → 609.13 | 2.44x | 0 / 1720320 |
| R3_highload_180u_c32 | 2124.95 → 1508.44 | 1.41x | 8409.33 → 1908.42 | 4.41x | 10927.34 → 1949.23 | 5.61x | 288.86 → 839.77 | 2.91x | 0 / 1935360 |

| Regime | Turn 1 TTFT p50 ms (A → B) | Turns 2–4 TPOT p50 ms (A → B) | Total tok/s (A → B) | Speedup | B CPU→GPU | B GPU→CPU |
| --- | --- | --- | --- | --- | --- | --- |
| R1_control_64u_c16 | 1940.67 → 1957.88 | 18.75 → 18.57 | 21143.68 → 21157.50 | 1.00x | 0.00 GiB @ - GB/s | 45.00 GiB @ 28.57 GB/s |
| R2_overflow_160u_c16 | 1803.52 → 1781.14 | 49.83 → 20.73 | 8248.13 → 20101.29 | 2.44x | 262.50 GiB @ 28.71 GB/s | 112.50 GiB @ 28.28 GB/s |
| R3_highload_180u_c32 | 2024.52 → 2028.66 | 88.97 → 24.15 | 9532.27 → 27712.51 | 2.91x | 295.31 GiB @ 28.46 GB/s | 126.56 GiB @ 28.08 GB/s |

![Exp 6 cached tokens and CPU–GPU transfer](assets/exp6_multiturn_cache_transfer.png)

R1 is the control. B cached 688128 tokens on the device and 0 on the host. It still wrote 45.00 GiB GPU→CPU at 28.57 GB/s, and reloaded 0.00 GiB. Turns 2–4 TTFT p50 went 818.46 → 835.50 ms (0.98x) and output tok/s 640.72 → 641.14 (1.00x). When the GPU pool still held the conversation, offloading did not buy throughput.

R2 is the overflow regime. A’s later-turn median TTFT was 2037.14 ms and output 249.94 tok/s. B’s later-turn median TTFT was 762.53 ms (2.67x) and output 609.13 tok/s (2.44x). B cached 0 device tokens and 1720320 host tokens, and moved 262.50 GiB CPU→GPU at 28.71 GB/s plus 112.50 GiB GPU→CPU at 28.28 GB/s. Turns 2–4 TPOT p50 went 49.83 → 20.73 ms. Total tok/s went 8248.13 → 20101.29 (2.44x).

R3 is the high-load regime. Later-turn median TTFT went 2124.95 → 1508.44 ms (1.41x). The tail moved more: p95 8409.33 → 1908.42 ms (4.41x) and p99 10927.34 → 1949.23 ms (5.61x). Output tok/s went 288.86 → 839.77 (2.91x). B cached 0 / 1935360 device / host tokens and moved 295.31 GiB CPU→GPU at 28.46 GB/s plus 126.56 GiB GPU→CPU at 28.08 GB/s. Turns 2–4 TPOT p50 went 88.97 → 24.15 ms. Total tok/s went 9532.27 → 27712.51 (2.91x).

### What this run shows

On the control load that still fit in the GPU pool, Config E GPU-only and Config E plus CPU offload finished later turns at essentially the same speed. On the two larger regimes, the GPU-only server’s later turns slowed down, and the offload server reloaded KV from host RAM at about 28 GB/s. Host cached-token counts were 0 on R1 and 1,720,320 and 1,935,360 on R2 and R3.

### Caveats

This log records one pass of each configuration and regime. It is a vLLM 0.34.0 run only; TensorRT-LLM CPU offloading is not in the log. The log does not describe how the multi-turn prompts were built, and it does not say whether the client used wave scheduling.

## Expected versus practically achieved

Only rows where the rehearsal checklist stated an expectation and this run measured the matching quantity.

| Knob | What the 7B rehearsal said to expect | What this 72B H100 run measured |
| --- | --- | --- |
| Distinct seed, prefix hits logged | Compare TTFT only after hits and queries are recorded | Every scored run logged a distinct seed. Prefix-on rows recorded hit rate 0.941. Prefix-off vLLM rows recorded a missing hit rate; TensorRT-LLM prefix-off rows recorded 0. |
| Prefix caching on a shared prompt | TTFT and hit rate should move. Concurrency-1 TPOT should not | Warm request 2: TRT-LLM 264.2 ms off vs 96.4 ms on; vLLM 231.0 ms off vs 40.2 ms on. Steady c=1 TTFT: TRT-LLM 291.9 vs 124.8 ms, TPOT 20.4 ms both; vLLM 224.1 vs 36.1 ms, TPOT 16.3 vs 16.7 ms. Hit rate 0.941. |
| FP8 KV at the same 0.90 memory | More tokens in the pool; high-concurrency TPOT and output should be read from the sweep, not assumed | TRT-LLM pool 222,848 → 446,496 tokens. vLLM 214,016 → 428,032. At Exp 2 concurrency 128, vLLM output 1363.8 → 1774.8 tok/s and preemptions 38 → 0. TRT-LLM output 719.1 → 1567.4 tok/s, with B2-c128 peak KV missing in the log. |
| Memory 0.95 as optional headroom | Keep it if the 0.90 pool shows preemptions or a full cache | vLLM Config A at concurrency 96 and 128: peak KV 100%, preemptions 28 and 38. Config B already removed those preemptions. Config C peak KV at concurrency 128 was 68.4% vs B's 76.6%, output 1776.2 vs 1774.8 tok/s. Extra 0.95 headroom past FP8 was small on this shape. |
| Sweep past the startup full-context line | Stop from peak KV, queue, preemptions, TPOT, and output tok/s | vLLM Config A full-context line was 26.12x. The cliff showed up at concurrency 96 on the 2048/512 shape, with peak KV 100%. |

The rehearsal numbers themselves are 7B results on smaller GPUs. They are not copied here as H100 predictions.

## Verdicts and learnings

**Baseline.** On Config A, vLLM beat TensorRT-LLM on TTFT, TPOT, and output tok/s in Exp 1. That is a same-weights, same-client comparison on this pod pair, not a general ranking of the two engines.

**KV cache is the high-concurrency limit on Config A.** vLLM filled the BF16 pool and preempted. TensorRT-LLM filled to 98.8%, did not pause, and queued, with a measured cliff at A2-c96 (192 prompts, concurrency 96, output 710.8 tok/s, TTFT p99 62404.7 ms). FP8 KV was the change that took both engines off that ceiling on the recorded rows.

**Prefix caching is the TTFT change when prompts share a long prefix.** Hit rate 0.941. Concurrency-1 TPOT stayed put. Combined Config E is FP8 KV plus 0.95 memory plus prefix caching. On the Exp 4 headline shape it raised output throughput and cut TTFT on both engines, and the two engines met near 3900 tok/s at concurrency 128.

**FP8 KV accuracy, on this suite, kept retrieval.** NIAH 20/20 everywhere. GSM8K moved +2 questions on TensorRT-LLM and −3 on vLLM. Combined 93/100 vs 92/100. Logprob drift stayed small. Greedy strings often diverged after an early token, which is why exact match is 40.0% / 34.3% while the task scores barely moved.

**Pod 2 needed a checkpoint resume.** The first vLLM Config E boot hung. Worker_TP1 logged `[Errno 14] Bad address` on `triton/backends/nvidia/bin/ptxas` while loading the AOT compile cache, then recompiled, while EngineCore timed out on `shm_broadcast`. The startup watchdog stopped that attempt after 1500 s, exit code 2, next step E4-warm1. The relaunch skipped Configs A–D from the network-volume checkpoints, Config E was ready in 75 s, and all 36 runs finished. TensorRT-LLM finished cleanly in 2496 s with 0 failed runs. After that finish, Always-restart looped until the pod was terminated at 19:12 IST, as the structured summary records.

**Cost.** The structured summary records starting balance $51.76, final balance $34.18, spend $17.58, cap $40. The pod logs do not contain those dollar figures.

This run did not measure Mixtral, NCCL, or dollars per million tokens. Those stay unfilled until their own result files exist.

**Exp 6, later vLLM-only multi-turn run.** On 2 January 2027, Config E GPU-only and Config E plus 160 GiB native CPU KV offloading finished 6/6 regimes and 3,232/3,232 requests. Turn 1 median TTFT stayed close. On R1, later-turn output stayed 640.72 → 641.14 tok/s. On R2 and R3, later-turn output rose 249.94 → 609.13 and 288.86 → 839.77 tok/s, and B recorded host cached tokens 1720320 and 1935360. Those A/B labels are this run’s Config E pair, not the earlier Config A baseline.
