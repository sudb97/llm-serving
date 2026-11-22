"""Send streaming chat requests and dump TTFT plus per-token times."""

import argparse
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def get_json(url: str, timeout: float = 30):
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
        return resp.status, json.loads(body)


def stream_chat(base_url: str, model: str, prompt: str, timeout: float = 60):
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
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
    except Exception as exc:  # skeleton records the failure instead of crashing the batch
        error = f"{type(exc).__name__}: {exc}"
    return {
        "prompt": prompt,
        "ttft_ms": None if ttft_ms is None else round(ttft_ms, 3),
        "token_times_ms": [round(value, 3) for value in token_times_ms],
        "tokens": tokens,
        "output": "".join(tokens),
        "error": error,
    }


def load_prompts(path: Path):
    prompts = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        prompts.append(item["prompt"] if isinstance(item, dict) else str(item))
    return prompts


def main(argv=None):
    parser = argparse.ArgumentParser(description="Streaming chat harness skeleton")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    health_status = None
    health_body = None
    health_error = None
    try:
        health_status, health_body = get_json(args.base_url.rstrip("/") + "/health")
    except Exception as exc:
        health_error = f"{type(exc).__name__}: {exc}"

    prompts = load_prompts(Path(args.prompts))
    workers = max(1, args.concurrency)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(
            pool.map(lambda prompt: stream_chat(args.base_url, args.model, prompt), prompts)
        )

    report = {
        "base_url": args.base_url,
        "model": args.model,
        "concurrency": args.concurrency,
        "health_status": health_status,
        "health_body": health_body,
        "health_error": health_error,
        "requests": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "health_status": health_status,
                "out": str(out),
                "requests": len(results),
            }
        )
    )
    if health_status != 200 or not results or any(row["error"] for row in results):
        return 1
    if any(not row["tokens"] for row in results):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
