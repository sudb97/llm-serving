"""Eval gate runner. Prints no PASS or FAIL while any limit is UNSET."""

import argparse
import json
from pathlib import Path


def limits_are_unset(text: str) -> bool:
    return "UNSET" in text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--thresholds", default="docs/eval-gate-threshold.md")
    parser.add_argument("--prompts", default="eval/prompts/fixed.jsonl")
    parser.add_argument("--gsm8k", default="eval/gsm8k_subset.json")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    threshold_text = Path(args.thresholds).read_text(encoding="utf-8")
    prompts = [
        json.loads(line)
        for line in Path(args.prompts).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    gsm = json.loads(Path(args.gsm8k).read_text(encoding="utf-8"))
    unset = limits_are_unset(threshold_text)
    lines = [
        "# Eval gate dry run",
        "",
        f"Fixed prompts loaded: {len(prompts)}",
        f"Local GSM slice loaded: {len(gsm)}",
        "lm-eval location: UNSET (laptop vs cloud).",
        "Official GSM8K item IDs: UNSET.",
        "",
    ]
    if unset:
        lines.append("thresholds: UNSET")
        lines.append("verdict: not issued")
        lines.append("")
        lines.append("No PASS or FAIL. A cutoff has not been chosen.")
    else:
        lines.append("thresholds: present, but this build still does not score them.")
        lines.append("verdict: not issued")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
