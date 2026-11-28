"""One client for every server. Records the same fields every run."""

import argparse
import json
import math
import shlex
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path


def percentile(values, pct):
    """Nearest-rank percentile. Empty input returns None."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = max(1, math.ceil(pct / 100.0 * len(ordered)))
    return ordered[rank - 1]


def round_or_none(value, digits=3):
    if value is None:
        return None
    return round(value, digits)


def get_text(url, timeout=30):
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", errors="replace")


def get_json(url, timeout=30):
    status, body = get_text(url, timeout=timeout)
    return status, json.loads(body)


def load_simple_yaml(path):
    """Flat key: value files. Comments and blank lines are ignored."""
    data = {}
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()
        if value in ("", "null", "~"):
            data[key] = None
        elif value in ("true", "false"):
            data[key] = value == "true"
        else:
            try:
                data[key] = int(value) if "." not in value else float(value)
            except ValueError:
                if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                    value = value[1:-1]
                data[key] = value
    return data


def load_prompts(path):
    prompts = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        prompts.append(item["prompt"] if isinstance(item, dict) else str(item))
    return prompts


def expand_prompts(prompts, concurrency):
    """Send every prompt. If concurrency is higher, repeat prompts so that many can be in flight."""
    if not prompts:
        return []
    count = max(len(prompts), concurrency)
    return [prompts[i % len(prompts)] for i in range(count)]


def iter_chat_events(base_url, model, messages, timeout=60):
    """One clock. Starts immediately before the streaming POST. Yields token events, then done."""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {"model": model, "messages": messages, "stream": True}
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started_wall = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    tokens = []
    token_times_ms = []
    ttft_ms = None
    last = started
    error = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_s = line[len("data:") :].strip()
                if data_s == "[DONE]":
                    break
                event = json.loads(data_s)
                choices = event.get("choices") or []
                delta = (choices[0].get("delta") if choices else None) or {}
                content = delta.get("content")
                if not content:
                    continue
                now = time.perf_counter()
                if ttft_ms is None:
                    ttft_ms = (now - started) * 1000.0
                else:
                    token_times_ms.append((now - last) * 1000.0)
                last = now
                tokens.append(content)
                elapsed = now - started
                running_tpot = (
                    sum(token_times_ms) / len(token_times_ms) if token_times_ms else None
                )
                yield {
                    "type": "token",
                    "content": content,
                    "ttft_ms": round_or_none(ttft_ms),
                    "tpot_ms": round_or_none(running_tpot),
                    "tok_per_s": round_or_none(len(tokens) / elapsed) if elapsed > 0 else None,
                }
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    wall_s = time.perf_counter() - started
    tpot_ms = sum(token_times_ms) / len(token_times_ms) if token_times_ms else None
    yield {
        "type": "done",
        "started_at": started_wall,
        "ttft_ms": round_or_none(ttft_ms),
        "token_times_ms": [round(value, 3) for value in token_times_ms],
        "output_token_count": len(tokens),
        "tpot_ms": round_or_none(tpot_ms),
        "tok_per_s": round_or_none(len(tokens) / wall_s) if wall_s > 0 else None,
        "wall_time_s": round_or_none(wall_s),
        "tokens": list(tokens),
        "output": "".join(tokens),
        "error": error,
    }


def stream_chat(base_url, model, prompt, timeout=60):
    messages = [{"role": "user", "content": prompt}]
    done = None
    for event in iter_chat_events(base_url, model, messages, timeout=timeout):
        if event["type"] == "done":
            done = event
    return {
        "prompt": prompt,
        "started_at": done["started_at"],
        "ttft_ms": done["ttft_ms"],
        "token_times_ms": done["token_times_ms"],
        "output_token_count": done["output_token_count"],
        "tpot_ms": done["tpot_ms"],
        "tokens": done["tokens"],
        "output": done["output"],
        "error": done["error"],
    }


def cost_per_million(rate_per_hour, tok_per_s):
    if rate_per_hour is None or not tok_per_s:
        return None
    return round(rate_per_hour * 1_000_000.0 / (tok_per_s * 3600.0), 6)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Same client and same metrics for every server")
    parser.add_argument("--config")
    parser.add_argument("--base-url")
    parser.add_argument("--model")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--gpu", default=None)
    parser.add_argument("--context", default=None)
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--prompts")
    parser.add_argument("--out")
    parser.add_argument("--usd-per-hour", type=float, default=None)
    parser.add_argument("--inr-per-hour", type=float, default=None)
    parser.add_argument("--metrics-url", default=None)
    parser.add_argument("--command-line", default=None, help="Recorded as run. Overrides argv.")
    args = parser.parse_args(argv)

    cfg = load_simple_yaml(args.config) if args.config else {}
    base_url = args.base_url or cfg.get("base_url")
    model = args.model or cfg.get("model")
    checkpoint = args.checkpoint if args.checkpoint is not None else cfg.get("checkpoint")
    gpu = args.gpu if args.gpu is not None else cfg.get("gpu")
    context = args.context if args.context is not None else cfg.get("context")
    concurrency = args.concurrency if args.concurrency is not None else cfg.get("concurrency") or 1
    prompts_path = args.prompts or cfg.get("prompts")
    out_path = args.out or cfg.get("out")
    metrics_url = args.metrics_url or cfg.get("metrics_url")
    if not base_url or not model or not prompts_path or not out_path:
        parser.error("base-url, model, prompts, and out are required")
    concurrency = int(concurrency)

    health_status = None
    health_body = None
    health_error = None
    try:
        health_status, health_body = get_json(base_url.rstrip("/") + "/health")
    except Exception as exc:
        health_error = f"{type(exc).__name__}: {exc}"

    prompts = expand_prompts(load_prompts(prompts_path), concurrency)
    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        results = list(pool.map(lambda prompt: stream_chat(base_url, model, prompt), prompts))
    wall_s = time.perf_counter() - wall_start

    ttfts = [row["ttft_ms"] for row in results if row["ttft_ms"] is not None]
    tpots = [row["tpot_ms"] for row in results if row["tpot_ms"] is not None]
    output_tokens = sum(row["output_token_count"] for row in results)
    error_count = sum(1 for row in results if row["error"])
    tok_per_s = (output_tokens / wall_s) if wall_s > 0 else None

    usd_cost = cost_per_million(args.usd_per_hour, tok_per_s)
    inr_cost = cost_per_million(args.inr_per_hour, tok_per_s)
    if args.usd_per_hour is not None and args.inr_per_hour is not None:
        cost_value = None
        cost_currency = None
    elif args.usd_per_hour is not None:
        cost_value = usd_cost
        cost_currency = "USD"
    elif args.inr_per_hour is not None:
        cost_value = inr_cost
        cost_currency = "INR"
    else:
        cost_value = None
        cost_currency = None

    command = shlex.split(args.command_line) if args.command_line else list(sys.argv)
    date = datetime.now(timezone.utc).date().isoformat()
    shared = {
        "concurrency": concurrency,
        "context": context,
        "model": model,
        "checkpoint": checkpoint,
        "gpu": gpu if gpu is not None else "none",
        "date": date,
        "command_line": command,
    }
    for row in results:
        row.update(shared)

    metrics_text = None
    metrics_error = None
    metrics_text_path = None
    if metrics_url:
        try:
            _, metrics_text = get_text(metrics_url)
        except Exception as exc:
            metrics_error = f"{type(exc).__name__}: {exc}"
        metrics_text_path = str(Path(out_path).with_suffix(".metrics.txt"))

    report = {
        **shared,
        "base_url": base_url,
        "prompt_file": str(prompts_path),
        "gpu_memory": "not reported",
        "usd_per_hour": args.usd_per_hour,
        "inr_per_hour": args.inr_per_hour,
        "cost_currency": cost_currency,
        "cost_per_1m_tokens": cost_value,
        "cost_per_1m_tokens_usd": usd_cost,
        "cost_per_1m_tokens_inr": inr_cost,
        "wall_time_s": round_or_none(wall_s),
        "output_tokens": output_tokens,
        "tok_per_s": round_or_none(tok_per_s),
        "error_count": error_count,
        "ttft_ms_p50": round_or_none(percentile(ttfts, 50)),
        "ttft_ms_p99": round_or_none(percentile(ttfts, 99)),
        "tpot_ms_p50": round_or_none(percentile(tpots, 50)),
        "tpot_ms_p99": round_or_none(percentile(tpots, 99)),
        "health_status": health_status,
        "health_body": health_body,
        "health_error": health_error,
        "metrics_error": metrics_error,
        "metrics_text_path": metrics_text_path,
        "not_a_cv_number": True,
        "requests": results,
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if metrics_text_path:
        Path(metrics_text_path).write_text(metrics_text or "", encoding="utf-8")
    print(json.dumps({"out": str(out), "requests": len(results), "error_count": error_count}))
    if health_status != 200 or not results or error_count or any(not row["tokens"] for row in results):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
