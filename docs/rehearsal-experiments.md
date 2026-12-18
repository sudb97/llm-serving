# Cheap single-GPU rehearsals

Four RunPod rehearsals on one GPU each, run before the paid 2× H100 SXM job. That job will serve `Qwen2.5-72B-Instruct-FP8-dynamic` with tensor parallel size 2. These pods served the 7B FP8 checkpoint instead, so the load path, the clocks, and the cache settings could be fixed before that job.

Every figure below is copied from the pod logs. The on-pod summary tables round some of those records to one decimal; where that rounding matters, it is named. These logs do not state an hourly rate.

| Experiment | When (IST, Asia/Calcutta) | GPU | vLLM | What it fixed |
| --- | --- | --- | --- | --- |
| 1. Weight loading | 16 Dec 2026, 1:12–1:32 AM | RTX A5000, 24564 MiB | 0.34.0 | Where `vllm serve` should read the checkpoint |
| 2. TTFT and TPOT | 16 Dec 2026, 11:40–11:48 PM | RTX 2000 Ada, 16380 MiB | 0.34.0 | In-pod clocks, and a prefix-cache trap |
| 3. KV capacity | 18 Dec 2026, 10:40–10:59 PM | RTX 4000 Ada, 20475 MiB | 0.34.0 | How far to push concurrency, and what FP8 KV changed |
| 4. Prefix caching | same pod as experiment 3 | same GPU | 0.34.0 | Shared system prompt, on versus off |

Experiment 1 ran for 1189 s and wrote `/workspace/results/load-bench-20261215-194219Z`. Experiment 2 ran for 445 s and wrote `/workspace/results/ttft-bench-20261216-181046Z`. Experiments 3 and 4 share one 1137 s log, `/workspace/results/kv-prefix-bench-20261218-171041Z`. Driver on all three pods was 595.112.07. Torch was 2.14.0.

## How the clocks are defined

A request does two kinds of work. **Prefill** reads the whole input and fills the KV cache. **Decode** then produces one output token at a time, rereading that cache.

**TTFT** (time to first token) is the wait until the first output token. The client clock runs from send to the first content token. The server clock is the vLLM `/metrics` mean: delta of the histogram sum divided by delta of the count, scraped inside the pod at `http://127.0.0.1:8000`. The KV-capacity log names that series `vllm:time_to_first_token_seconds`.

**TPOT** (time per output token) is the mean gap between later output tokens. The first token is TTFT, not TPOT.

**KV cache** is the GPU memory that holds attention keys and values for tokens already processed. After the weights are placed, vLLM turns leftover GPU memory, up to `--gpu-memory-utilization`, into a token pool. Startup prints that pool and the most concurrent requests that would fit if every request were `max_model_len` tokens long.

**Prefix caching** keeps those blocks after a request finishes. A later request that starts with the same tokens can reuse them. Hits and queries are counted separately. The first request that brings a prefix in records queries and no hits.

## Experiment 1 — where the weights should be read from

Pod: NVIDIA RTX A5000, 24564 MiB, 96 CPUs reported, vLLM 0.34.0, `runai-model-streamer` 0.17.3, `hf_xet` 1.8.0, safetensors 0.8.0. Container root was a 60G overlay with 16M used. Swap was 0. `free` printed Mem total 503 and available 417 and did not name the unit. The figure the loader itself used is below: 7.97 GiB available RAM.

`/workspace` was a geesefs FUSE mount (`817948ce-8a5f-4dc3-8adc-cb841cb812b0`), reported as 1.0P. It already held three checkpoints: `Qwen2.5-72B-Instruct-FP8-dynamic` (16 shards), `Qwen2.5-7B-Instruct-FP8-dynamic` (2 shards, 4985986696 and 3722801872 bytes), and `Qwen2.5-7B-Instruct` (4 shards). The raw reads below used 72B shards. Every `vllm serve` in this pod used a 7B checkpoint. This rehearsal did not time a 72B engine load.

### Geesefs, read as files

One thread read the volume at 137.5 MB/s. The parallel reads were 382.3 MB/s and 317.6 MB/s. The 8-way copy, including the final sync, was 318.7 MB/s.

| Test | What was read | GB | Seconds | MB/s | Status |
| --- | --- | --- | --- | --- | --- |
| T1, 1 thread, 16MB reads, to `/dev/null` | one 72B shard | 4.88 | 35.51 | 137.5 | ok |
| T2a, 4 threads, one file each, to `/dev/null` | four 72B shards | 19.31 | 50.52 | 382.3 | ok |
| T2b, `xargs -P 8 cp` plus a final sync | eight 72B shards, volume to local disk | 38.63 | 121.19 | 318.7 | ok |
| T2c, 16 threads, 8 ranges per file, to `/dev/null` | three 72B shards | 12.39 | 39.02 | 317.6 | ok |

### Prefetch from the volume

T3 started `vllm serve` on `/workspace/models/Qwen2.5-7B-Instruct-FP8-dynamic` with `--safetensors-load-strategy prefetch`, `--max-model-len 2048`, `--enforce-eager`, port 8011, `--gpu-memory-utilization 0.9`. The checkpoint was the two FP8 shards, 8.71 GB, which the loader reported as 8.11 GiB on filesystem type `FUSE.GEESEFS`.

vLLM warned that `safetensors_load_strategy='prefetch'` was explicit and that the checkpoint (8.11 GiB) exceeds 90% of available RAM (7.97 GiB), and that this may cause an out-of-memory error. Prefetch then started in the background with `num_threads=8` and `block_size=16777216` bytes. It logged 10% (1/2) at 19:48:09Z. The engine received SIGTERM at 19:56:31Z. The result status is `timeout`. Loading-weights time, model-loading time, and MB/s are all null. The log does not contain an out-of-memory line. A note on that row says an earlier default (lazy) baseline was 117.93 s. That baseline is not a separate result row in this run.

Prefetch copies the checkpoint into the page cache before the load proceeds. The loader reported 7.97 GiB available for an 8.11 GiB checkpoint, and swap was 0. The result of that attempt is the timeout above.

### Hugging Face Xet onto local disk

T4a downloaded `RedHatAI/Qwen2.5-7B-Instruct-FP8-dynamic` to `/root/lb-local/hf-7b-fp8` with `HF_XET_HIGH_PERFORMANCE=1`. Safetensors bytes were 8.71 GB in 10.4 s, 837.2 MB/s. The note says the wall clock includes the small files. This log does not say whether `HF_TOKEN` was set for that download.

T4b then served that local directory with vLLM's default lazy load. Loading weights took 3.76 s (2316.2 MB/s). Model loading took 8.002536 s. Launch to loaded was 35.2 s. The files had just been written, so part of that read was still in the page cache. 2316.2 MB/s is the warm-cache measurement, not a cold-disk rate.

### `runai_streamer`

T5a served `/workspace/models/Qwen2.5-7B-Instruct` (the BF16 7B, 15.23 GB, four shards) with `--load-format runai_streamer` and `concurrency` 16. The log marks it as a different, larger model than T3, read cold. Model loading took 195.796479 s, 77.8 MB/s. Launch to loaded was 227.2 s. That is slower than the parallel raw reads of the same filesystem.

T5b ran the same streamer, same concurrency, on the local FP8 files from T4a. Those files were already in the page cache from T4b. Model loading took 10.025875 s, 868.6 MB/s. Launch to loaded was 37.7 s. On those warm local files, default lazy model loading (8.002536 s) beat the streamer.

### What this locks

Serve from a local copy filled by `hf download` with `HF_XET_HIGH_PERFORMANCE=1`, and use vLLM's default lazy load. Keep the global volume `llm-serving_storage` as the fallback copy. The load bench saw that volume as the geesefs mount at `/workspace`. Pointing `vllm serve` at that mount, either with prefetch or with `runai_streamer`, was the path that timed out or crawled.

The load-bench log does not record `HF_TOKEN`. The TTFT pod warned that its Hub requests were unauthenticated. The KV/prefix pod recorded `HF_TOKEN: set (value not printed)`. That token is the RunPod secret `{{ RUNPOD_SECRET_hf_token }}`. No secret value belongs in this file or in a log line.

## Experiment 2 — TTFT and TPOT measured inside the pod

Pod: NVIDIA RTX 2000 Ada Generation, 16380 MiB. Cgroup memory limit 30999998464 bytes, which the log labels 28 GiB. 48 CPUs reported. vLLM 0.34.0. No separate geesefs use for the model: `HF_XET_HIGH_PERFORMANCE=1 hf download RedHatAI/Qwen2.5-7B-Instruct-FP8-dynamic --local-dir /root/models/qwen7b-fp8` finished in 21.8 s (8708 MB). During the fetch the Hub warned: unauthenticated requests, and that `HF_TOKEN` enables higher rate limits and faster downloads. The download still completed.

`vllm serve` listened on `127.0.0.1:8000` with `--max-model-len 8192` and `--gpu-memory-utilization 0.9`. Launch to `/health` 200 was 111 s. Model loading took 8.18 GiB and 7.914352 s. Available KV cache memory was 4.52 GiB: 74,752 tokens, maximum concurrency 9.12x for an 8,192-token request. Three warm-up requests were discarded (client TTFT 70.4 ms, 60.5 ms, 58.0 ms). The scored tool is recorded as `vllm-bench`. The summary says the GPU-side numbers were measured inside the pod at `http://127.0.0.1:8000`, with no internet proxy.

Weights and KV share the GPU. On this 16380 MiB card the 7B FP8 weights occupied 8.18 GiB and left 4.52 GiB for the token pool. The 9.12x line is the full-context ceiling. Runs a–d use concurrency 1 or 8. Run e uses 16.

| Run | Conc. | In | Out | n | Client TTFT mean / p50 / p99 (ms) | Server TTFT (ms) | Client − server (ms) | Prefill (ms) | Queue (ms) | TPOT (ms) | Out tok/s | Prefix hits / queries |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| a | 1 | 128 | 64 | 20 | 73.78 / 73.97 / 76.27 | 69.97 | 3.81 | 63.68 | 0.03 | 39.0 | 25.28 | 0 / 3140 |
| b | 1 | 1024 | 64 | 20 | 264.87 / 263.03 / 301.28 | 257.23 | 7.64 | 244.35 | 0.03 | 39.23 | 23.38 | 2560 / 21060 |
| c | 1 | 4096 | 64 | 10 | 898.7 / 897.6 / 913.74 | 889.85 | 8.85 | 858.55 | 0.03 | 40.1 | 18.68 | 10176 / 41250 |
| d | 8 | 1024 | 128 | 64 | 803.49 / 856.4 / 1833.12 | 793.62 | 9.87 | 623.23 | 5.97 | 47.15 | 150.47 | 20416 / 67392 |
| e | 16 | 1024 | 128 | 64 | 194.54 / 187.76 / 311.99 | 176.59 | 17.95 | 123.49 | 0.04 | 44.63 | 348.19 | 65536 / 67392 |

All five runs completed with 0 failures. Request throughput was 0.395, 0.365, 0.292, 1.176, and 2.72 req/s.

### Client clock versus `/metrics`

The client-minus-server gaps are 3.81, 7.64, 8.85, 9.87, and 17.95 ms. The log does not state a 4–18 ms band. Server TTFT is the `/metrics` delta sum over delta count. At concurrency 1 the queue mean was 0.03 ms, and prefill (63.68, 244.35, 858.55 ms) accounts for most of the server TTFT (69.97, 257.23, 889.85 ms). Lengthening the input from 128 to 1024 to 4096 tokens is what moved TTFT.

### Decode TPOT

The log does not contain a calculated roofline (no bandwidth ceiling, no peak-FLOP ceiling). The measured decode cost is mean TPOT. At concurrency 1 it was 39.0, 39.23, and 40.1 ms while client mean TTFT moved from 73.78 ms to 898.7 ms. Output throughput at that concurrency was 25.28, 23.38, and 18.68 tok/s. Decode did not pay the prefill again.

Concurrency 8 is run d: same 1024-token inputs as run b, but 64 prompts, 128 output tokens, and eight in flight. Mean TPOT rose to 47.15 ms. Output throughput rose to 150.47 tok/s. Mean queue was only 5.97 ms. The TTFT damage was prefill under the batch: mean prefill 623.23 ms, mean client TTFT 803.49 ms, p99 client TTFT 1833.12 ms.

### Run e and the prefix cache

Run e used the same input length, output length, and prompt count as run d, at concurrency 16. That is above the startup full-context ceiling of 9.12x. All 64 requests completed. Prefix-cache hits were 65536 of 67392 queries, against 20416 of 67392 on run d. The query count is the same on both runs. The hit count on run e is 65536, and 64 prompts × 1024 input tokens is 65536. Client mean TTFT was 194.54 ms and output throughput 348.19 tok/s, against 803.49 ms and 150.47 tok/s on run d. Mean prefill fell from 623.23 ms to 123.49 ms.

This log does not record the random seed, and it does not contain a rerun. The higher concurrency did not make the model faster. The cache did: most of the input tokens were hits, so prefill shrank and TTFT followed. The later KV bench is the one that records the guard. It states a distinct seed per run, turns prefix caching off for the capacity sweep, and logs hits and queries on every row.

## Experiment 3 — KV pool, concurrency, and FP8 KV

Same pod as experiment 4. NVIDIA RTX 4000 Ada Generation, 20475 MiB. Cgroup limit 70999998464 bytes, labelled 66 GiB. 128 CPUs reported. `/workspace` was not a separate mount. `HF_TOKEN` was set and the value was not printed. `HF_XET_HIGH_PERFORMANCE=1` download of `RedHatAI/Qwen2.5-7B-Instruct-FP8-dynamic` to `/root/models/qwen7b-fp8` took 22.9 s for 8708 MB, 380.3 MB/s.

Three servers, prefix caching off, `--max-model-len 8192`, host `127.0.0.1` port 8000. Each run's tool is `vllm-bench`, with a distinct seed, input 2048, output 512, and random unique prompts. Peak KV is the max of `vllm:kv_cache_usage_perc`, and peak waiting is the max of `vllm:num_requests_waiting`, sampled every 0.25 s. Preemptions are the delta of `vllm:num_preemptions_total`. Every run below recorded 0 preemptions and 0 prefix hits.

| Config | Flag | GPU util. | Ready (s) | KV tokens | Max concurrency at 8192 | Model (GiB) | KV memory (GiB) | Logged `kv_cache_dtype` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | `--kv-cache-dtype auto` | 0.90 | 107 | 140,288 | 17.12x | 8.18 | 8.05 | auto |
| B | `--kv-cache-dtype fp8` | 0.90 | 87 | 253,952 | 31.00x | 8.18 | 8.05 | torch |
| C | `--kv-cache-dtype fp8` | 0.95 | 51 | 299,008 | 36.50x | 8.18 | 9.55 | torch |

Model loading was 8.18 GiB on each server (8.256201 s, 7.399763 s, 7.220167 s). A and B were handed the same 8.05 GiB of KV memory. B's pool held 253,952 tokens where A held 140,288. C raised utilization to 0.95, was handed 9.55 GiB, and held 299,008 tokens.

B and C were started with `--kv-cache-dtype fp8`. The startup record's `log_kv_cache_dtype` for both is `torch`. The token counts are the measurement of what changed. The logged dtype field did not echo the flag.

The startup concurrency (17.12x, 31.00x, 36.50x) is how many simultaneous 8,192-token requests fit in the pool. The sweep did not send 8,192-token requests. It sent 2048 in and 512 out, at concurrency 8, 16, 32, and 48. Forty-eight is past A's 17.12x full-context line. That is the useful stress: fill the pool with the real shape, and read peak KV, queue, preemptions, and TPOT, rather than stopping at the startup line.

### The sweep

Seeds were 1001 through 1012, one per run. Prompt counts were 16, 32, 48, and 48 at concurrency 8, 16, 32, and 48. Failed requests were 0 on every row.

| Run | Client TTFT mean (ms) | Queue (ms) | Prefill (ms) | TPOT mean (ms) | Out tok/s | Peak KV % | Peak waiting |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A-c8 | 1348.5 | 375.29 | 764.37 | 31.15 | 236.56 | 15.0 | 5 |
| A-c16 | 1988.39 | 914.37 | 808.56 | 37.63 | 384.07 | 29.9 | 13 |
| A-c32 | 3801.07 | 2594.35 | 893.79 | 48.6 | 477.72 | 59.5 | 29 |
| A-c48 | 7667.88 | 6342.51 | 922.23 | 61.08 | 618.75 | 88.6 | 44 |
| B-c8 | 1242.05 | 268.57 | 754.43 | 29.61 | 249.41 | 8.3 | 5 |
| B-c16 | 1845.15 | 789.58 | 796.84 | 34.39 | 419.6 | 16.5 | 13 |
| B-c32 | 3613.21 | 2498.25 | 817.82 | 42.21 | 540.81 | 33.0 | 29 |
| B-c48 | 7167.1 | 5917.74 | 820.88 | 49.52 | 739.71 | 48.9 | 44 |
| C-c8 | 1241.82 | 267.99 | 753.16 | 29.55 | 249.94 | 7.0 | 5 |
| C-c16 | 1835.39 | 794.72 | 793.78 | 34.32 | 420.58 | 14.0 | 13 |
| C-c32 | 3589.58 | 2474.96 | 816.07 | 42.13 | 542.15 | 27.9 | 28 |
| C-c48 | 7167.49 | 5947.05 | 820.49 | 49.44 | 740.57 | 41.6 | 44 |

The on-pod summary rounds the concurrency-48 TPOT to 61.1, 49.5, and 49.4 ms, and the output rates to 618.8, 739.7, and 740.6 tok/s. Peak KV at that concurrency is 88.6%, 48.9%, and 41.6% in both the summary and the records. The 61.1 → 49.5 ms and 618.8 → 739.7 tok/s pair is A-c48 against B-c48. C-c48 stays at 49.4 ms and 740.6 tok/s in that summary.

On A, output throughput was still rising at concurrency 48 (477.72 tok/s at 32, 618.75 tok/s at 48) with 0 preemptions and peak KV 88.6%. Mean prefill only moved from 764.37 ms at concurrency 8 to 922.23 ms at 48. Mean queue moved from 375.29 ms to 6342.51 ms, with peak waiting 44. That queue is what blew up TTFT. Decode got more expensive per token (TPOT 31.15 ms to 61.08 ms) and the GPU still produced more output tokens per second because more requests were in flight (peak running equals the concurrency on every row: 8, 16, 32, 48).

B put more tokens in the same 8.05 GiB, so the same 48-way batch filled 48.9% of the pool instead of 88.6%. Mean TPOT at concurrency 48 was 49.52 ms against A's 61.08 ms, and output throughput was 739.71 tok/s against 618.75. The gap is small when the batch is narrow (concurrency 8: TPOT 31.15 vs 29.61 ms, output 236.56 vs 249.41 tok/s) and wider when the batch is wide. Decode rereads the cache on every new token, so a denser cache shows up first as a high-concurrency TPOT change. That is the FP8 comparison this log actually contains. It is a 7B measurement on this GPU, with the dtype-field caveat above.

C's larger pool cut concurrency-48 peak KV from 48.9% to 41.6%. Mean TPOT was 49.44 ms and output throughput 740.57 tok/s, beside B's 49.52 ms and 739.71 tok/s. Extra KV memory past B did not change decode speed on this 2048/512 shape. Preemptions were already 0.

For the H100 run, the lesson from this sweep is procedural. Record the startup token count and the full-context concurrency line, then keep going past that line with the prompt shape you will actually serve. Stop from the measurements: preemptions, peak KV, queue time, TPOT, and output tok/s. On this card, stopping at 17.12x would have skipped the rows where output throughput was still climbing, and it would have hidden that TTFT was queue time.

## Experiment 4 — prefix caching on a shared system prompt

Same GPU and the same downloaded checkpoint. Two more servers, both `--kv-cache-dtype auto`, `--gpu-memory-utilization 0.90`, `--max-model-len 8192`. One with `--no-enable-prefix-caching` (P-off), one with `--enable-prefix-caching` (P-on). Each was ready in 51 s, with the same pool: 149,504 tokens, 8.57 GiB of KV memory, model 8.18 GiB, maximum concurrency 18.25x. The engine log says `enable_prefix_caching` False on P-off and True on P-on.

That pool is not config A's 140,288 tokens / 8.05 GiB, even though the flags match A's. Compare P-off with P-on. They match each other.

The bench built each prompt as a shared system prompt plus a unique suffix. The summary header calls the shared prompt ~2048 tokens and, for the steady state, the suffix ~128 tokens. The measured prompt lengths are longer than those labels: the steady-state samples are 4594–4630 tokens, and the warm-up summary lists 4615, 4622, 4620, and 4621. The before/after below uses those measured requests.

Each server's first traffic was two sequential warm-up requests. The log says there was no other warm-up before them. The tool for the steady state was `prefix-client`, output length 64.

### Warm-up, request 1 versus request 2

| Server | Request | Client TTFT (ms) | Server TTFT (ms) | Prompt tokens | Hits / queries | Hit rate |
| --- | --- | --- | --- | --- | --- | --- |
| P-off | 1 | 696.21 | 688.52 | 4615 | 0 / 0 | — |
| P-off | 2 | 699.66 | 693.4 | 4622 | 0 / 0 | — |
| P-on | 1 | 694.98 | 689.35 | 4620 | 0 / 4620 | 0.000 |
| P-on | 2 | 92.92 | 87.16 | 4621 | 4288 / 4621 | 0.928 |

With caching off, request 2 paid a full prefill again: client TTFT 696.21 ms then 699.66 ms, and the counters stayed at 0 because the feature was off.

With caching on, request 1 was still a full prefill. Client TTFT 694.98 ms, server 689.35 ms, 0 hits out of 4620 queries. That request is what fills the cache. Request 2 reused the prefix: client TTFT 92.92 ms, server 87.16 ms, 4288 hits out of 4621 queries, hit rate 0.928. The two request-1 times match (694.98 ms versus 696.21 ms). The speedup is request 2, and only on the server that had caching on.

### Steady state

Distinct seeds: P-off used 1014 and 1015, P-on used 1017 and 1018. Failed requests were 0. Hit rate on P-on-c1 is the record's 0.9291 (the summary prints 0.929). P-on-c8's record is 0.93 (the summary prints 0.930).

| Run | Conc. | n | Duration (s) | Client TTFT mean / p50 / p99 (ms) | Server TTFT (ms) | Prefill (ms) | Queue (ms) | TPOT (ms) | Out tok/s | Peak KV % | Hits / queries |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P-off-c1 | 1 | 10 | 23.68 | 697.12 / 697.31 / 699.55 | 690.7 | 676.2 | 0.03 | 26.52 | 27.02 | 3.2 | 0 / 0 |
| P-on-c1 | 1 | 10 | 17.58 | 87.05 / 86.74 / 92.38 | 80.66 | 65.35 | 0.02 | 26.52 | 36.4 | 3.2 | 42880 / 46153 |
| P-off-c8 | 8 | 24 | 21.79 | 2016.6 / 1495.6 / 5310.8 | 2004.95 | 1182.2 | 613.73 | 82.03 | 70.49 | 25.3 | 0 / 0 |
| P-on-c8 | 8 | 24 | 6.72 | 348.73 / 365.24 / 501.76 | 329.73 | 265.97 | 0.02 | 29.81 | 228.58 | 5.1 | 102912 / 110656 |

At concurrency 1, mean TPOT is 26.52 ms on both servers. Prefix caching did not change single-stream decode. It changed prefill: 676.2 ms to 65.35 ms, and client mean TTFT from 697.12 ms to 87.05 ms. Peak KV stayed 3.2%. The hit rate on the caching server was 0.9291.

At concurrency 8 the same reuse also cleared the queue. Mean queue fell from 613.73 ms to 0.02 ms, peak waiting from 6 to 0, mean prefill from 1182.2 ms to 265.97 ms, and client mean TTFT from 2016.6 ms to 348.73 ms (p99 from 5310.8 ms to 501.76 ms). Mean TPOT fell from 82.03 ms to 29.81 ms, output throughput rose from 70.49 tok/s to 228.58 tok/s, and the wall clock for 24 prompts fell from 21.79 s to 6.72 s. Peak KV fell from 25.3% to 5.1%. Concurrency-1 TPOT stayed 26.52 ms, so the cache did not change single-stream decode. At concurrency 8 the rows move together: fewer prefix misses, a shorter prefill, an empty queue, and a lower peak KV. Hit rate was 0.93 (102912 / 110656).

## Checklist for the 2× H100 SXM run

Decisions these four logs actually fix. The paid run is still `Qwen2.5-72B-Instruct-FP8-dynamic` at tensor parallel size 2 on two H100 SXM GPUs. Nothing here starts that pod.

| Decision | What the rehearsal measured |
| --- | --- |
| Download with `HF_XET_HIGH_PERFORMANCE=1` onto local container disk. Start vLLM from that path with the default lazy loader. | FP8 7B safetensors, 8.71 GB in 10.4 s at 837.2 MB/s, then loading weights 3.76 s. The 3.76 s read was page-cache warm. |
| Keep global volume `llm-serving_storage` as the fallback copy. Load vLLM from local disk first. | The geesefs mount at `/workspace` read at 137.5 MB/s on one stream. Parallel reads were 382.3 and 317.6 MB/s. An 8-way copy including sync was 318.7 MB/s. `runai_streamer` on that mount took 195.796479 s (77.8 MB/s) for the cold BF16 7B. |
| Do not set `--safetensors-load-strategy=prefetch` when available RAM is below the checkpoint. | 8.11 GiB checkpoint, 7.97 GiB available RAM, swap 0, warning that this may run out of memory, prefetch stuck after 10% (1/2), result `timeout`. No OOM line in the log. |
| Set `HF_TOKEN` from the RunPod secret `{{ RUNPOD_SECRET_hf_token }}`. Log that it is set. Do not log the value. | TTFT download warned that requests were unauthenticated and still finished in 21.8 s. KV/prefix download logged `HF_TOKEN: set (value not printed)` and finished in 22.9 s at 380.3 MB/s. |
| Bench inside the pod at `http://127.0.0.1:8000`. Record client TTFT and the `/metrics` histogram mean side by side. | Gaps were 3.81, 7.64, 8.85, 9.87, and 17.95 ms. The log does not state a 4–18 ms band. |
| One distinct seed per scored run. Log prefix hits and queries before comparing TTFT across runs. | Run e, same 1024/128/64 shape as run d, recorded 65536/67392 hits and client TTFT 194.54 ms, against run d's 20416/67392 and 803.49 ms. The TTFT log has no seed. The KV sweep used seeds 1001–1012 and recorded 0 hits with prefix caching off. |
| Turn prefix caching on when requests share a long system prompt. Judge it by TTFT and hit rate. Do not expect concurrency-1 TPOT to move. | Warm request 2: client TTFT 699.66 ms with caching off, 92.92 ms with caching on (4288/4621, hit rate 0.928). Steady state, concurrency 1: client TTFT 697.12 vs 87.05 ms, TPOT 26.52 ms both. Concurrency 8: client TTFT 2016.6 vs 348.73 ms, output 70.49 vs 228.58 tok/s, queue 613.73 vs 0.02 ms. |
| At startup, write down KV tokens and the maximum concurrency for an 8,192-token request. Sweep concurrency past that line on the real prompt shape. Read peak KV, queue, preemptions, TPOT, and output tok/s. | Baseline pool 140,288 tokens, 17.12x. At concurrency 48: peak KV 88.6%, preemptions 0, queue 6342.51 ms, prefill 922.23 ms, TPOT 61.08 ms, output 618.75 tok/s, still above the concurrency-32 output of 477.72 tok/s. |
| Include `--kv-cache-dtype fp8` in that sweep, at the same GPU memory utilization as `auto`. Record the flag and the engine's logged `kv_cache_dtype`. | Same 8.05 GiB held 253,952 tokens instead of 140,288. Concurrency-48 TPOT 49.52 ms and output 739.71 tok/s, peak KV 48.9%. The startup field `log_kv_cache_dtype` was `torch` on that fp8 launch. |
| Treat `--gpu-memory-utilization 0.95` as optional headroom. Keep it only if the 0.90 pool shows preemptions or a full cache on the real shape. | 0.95 grew the pool to 299,008 tokens and 9.55 GiB and cut concurrency-48 peak KV to 41.6%. TPOT was 49.44 ms and output 740.57 tok/s, beside 49.52 ms and 739.71 tok/s at 0.90. |

These are 7B measurements on three single GPUs. They fix the procedure for the 72B run. They are not 72B or H100 results.
