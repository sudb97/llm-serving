"""Compare two greedy traces. Exits 0 even when they differ."""

import argparse
import json
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--left", required=True)
    parser.add_argument("--right", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--demo-tolerance",
        type=float,
        default=None,
        help="Demo only. Not the project rule. The project limit is UNSET.",
    )
    args = parser.parse_args()
    left = load(args.left)
    right = load(args.right)
    n = min(len(left), len(right))
    first = None
    max_gap = 0.0
    for i in range(n):
        gap = abs(float(left[i]["logprob"]) - float(right[i]["logprob"]))
        max_gap = max(max_gap, gap)
        same = left[i]["token"] == right[i]["token"] and left[i]["id"] == right[i]["id"]
        if not same and first is None:
            first = i
    if len(left) != len(right) and first is None:
        first = n
    lines = [
        "# Divergence dry run",
        "",
        "Project logprob limit: UNSET.",
    ]
    if args.demo_tolerance is not None:
        lines.append(
            f"Demo tolerance used for this print only: {args.demo_tolerance}. Not the project rule."
        )
        if max_gap > args.demo_tolerance:
            lines.append(f"Demo warning: max absolute logprob gap {max_gap:.6g} is past the demo number.")
        else:
            lines.append(f"Demo note: max absolute logprob gap {max_gap:.6g} is inside the demo number.")
    else:
        lines.append(f"Max absolute logprob gap on compared tokens: {max_gap:.6g}. No limit applied.")
    if first is None:
        lines.append("First divergent index: none in this pair.")
    else:
        a = left[first] if first < len(left) else {"token": "<missing>", "id": None, "logprob": None}
        b = right[first] if first < len(right) else {"token": "<missing>", "id": None, "logprob": None}
        delta = None
        if a.get("logprob") is not None and b.get("logprob") is not None:
            delta = float(a["logprob"]) - float(b["logprob"])
        lines.append(f"First divergent index: {first}")
        lines.append(f"Left token: {a.get('token')} id={a.get('id')}")
        lines.append(f"Right token: {b.get('token')} id={b.get('id')}")
        lines.append(f"Logprob delta (left minus right): {delta}")
    text = "\n".join(lines) + "\n"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
