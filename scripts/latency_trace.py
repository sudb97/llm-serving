"""Join harness timings with an optional metrics snapshot. No Nsight here."""

import argparse
import json
from pathlib import Path


def percentile(values, pct):
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    import math
    rank = max(1, math.ceil(pct / 100.0 * len(ordered)))
    return ordered[rank - 1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--harness", required=True)
    parser.add_argument("--metrics", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    data = json.loads(Path(args.harness).read_text(encoding="utf-8"))
    rows = data.get("requests") or []
    metrics_note = "no metrics file"
    if args.metrics:
        text = Path(args.metrics).read_text(encoding="utf-8")
        metrics_note = f"{len(text.splitlines())} lines in {args.metrics}"
    ttft = [r["ttft_ms"] for r in rows if r.get("ttft_ms") is not None]
    tpot = [r["tpot_ms"] for r in rows if r.get("tpot_ms") is not None]
    lines = [
        "# Latency breakdown",
        "",
        "Queue wait: not reported by the stand-in.",
        f"Metrics: {metrics_note}",
        "",
        "| piece | p50 ms | p99 ms |",
        "| --- | --- | --- |",
        f"| TTFT / prefill | {percentile(ttft, 50)} | {percentile(ttft, 99)} |",
        f"| TPOT / decode | {percentile(tpot, 50)} | {percentile(tpot, 99)} |",
        "| vLLM minus TensorRT-LLM | n/a | n/a |",
        "",
        "No second server was measured, so the gap is n/a.",
        "",
        "| request | queue wait | TTFT ms | TPOT ms |",
        "| --- | --- | --- | --- |",
    ]
    for i, row in enumerate(rows):
        lines.append(f"| {i} | not reported | {row.get('ttft_ms')} | {row.get('tpot_ms')} |")
    text = "\n".join(lines) + "\n"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
