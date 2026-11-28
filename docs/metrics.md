# Metrics

The harness is one stopwatch. Every server gets the same questions and the same fields. Numbers from the laptop stand-in prove the stopwatch works. They are not resume numbers.

## When the clocks start

The clock for a request starts immediately before the client opens the connection and sends `POST /v1/chat/completions` with `stream: true`.

**TTFT** is the time until the first piece of the reply arrives, in milliseconds.

**TPOT** for one request is the average gap between the later pieces, in milliseconds. The first piece is TTFT, not TPOT. A reply with only one piece has no TPOT.

## The whole run

**p50** is the middle value (nearest-rank). **p99** is the slow end: the value at rank `ceil(0.99 × count)`. One request uses that request's own number.

- `ttft_ms_p50` / `ttft_ms_p99` use each request's TTFT.
- `tpot_ms_p50` / `tpot_ms_p99` use each request's average TPOT. Requests with no later pieces are left out.

**tok/s** (`tok_per_s`) is every output piece divided by the wall-clock seconds from the first send until the last reply finishes.

**gpu_memory** is `"not reported"` unless a server actually reports GPU memory. The stand-in does not.

**cost_per_1m_tokens** is empty (`null`) unless `--usd-per-hour` or `--inr-per-hour` is passed. The formula is `rate_per_hour × 1,000,000 / (tok_per_s × 3600)`. No rate was paid on the laptop, so the field stays null. If both currency flags are passed, the single field stays null and the two currency-specific fields are filled instead.

## Fields on every run and every request row

| Field | Meaning |
| --- | --- |
| concurrency | How many requests were allowed in flight. |
| context | Context length the config asked for. Null on the stand-in: it has no context window. |
| model | Name sent to the server. |
| checkpoint | Weight file name. Null or `UNSET` until a real file is chosen. |
| gpu | GPU the config names. `none` on the laptop. |
| date | UTC date of the run. |
| command_line | The argv of this run. |
| gpu_memory | `"not reported"` on the stand-in. |
| cost_per_1m_tokens | Null when no rental rate was passed. |
| ttft_ms, tpot_ms | That request. |
| ttft_ms_p50, ttft_ms_p99, tpot_ms_p50, tpot_ms_p99, tok_per_s | The run. |
| output_token_count / output_tokens | Pieces in the reply. |
| error / error_count | Failed requests. |
| not_a_cv_number | True for stand-in runs. |
| metrics_text_path | Optional copy of a `/metrics` page, saved beside the JSON. Names on a real vLLM server are checked later, on the machine that runs it. |
