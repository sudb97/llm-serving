"""Chat forwarder. Same clock as the batch client. History stays in the browser."""

import argparse
import json
import sys
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from harness.__main__ import iter_chat_events


def write_row(out_dir, row):
    folder = Path(out_dir) / row["date"]
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%H%M%S%f")
    path = folder / f"{stamp}.json"
    path.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    return path


def build_row(args, messages, done, saved_command):
    prompt = ""
    for message in reversed(messages):
        if message.get("role") == "user":
            prompt = message.get("content") or ""
            break
    return {
        "kind": "chat",
        "prompt": prompt,
        "messages": messages,
        "output": done["output"],
        "started_at": done["started_at"],
        "ttft_ms": done["ttft_ms"],
        "tpot_ms": done["tpot_ms"],
        "tok_per_s": done["tok_per_s"],
        "output_token_count": done["output_token_count"],
        "wall_time_s": done["wall_time_s"],
        "error": done["error"],
        "concurrency": 1,
        "context": args.context,
        "model": args.model,
        "checkpoint": args.checkpoint,
        "gpu": args.gpu,
        "gpu_memory": "not reported",
        "date": datetime.now(timezone.utc).date().isoformat(),
        "command_line": saved_command,
        "base_url": args.base_url,
        "cost_per_1m_tokens": None,
        "not_a_cv_number": True,
    }


def make_handler(args, page_bytes, saved_command):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *parts):
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % parts))

        def do_GET(self):
            if self.path.split("?", 1)[0] not in ("/", "/index.html"):
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page_bytes)))
            self.end_headers()
            self.wfile.write(page_bytes)

        def do_POST(self):
            if self.path.split("?", 1)[0] != "/chat":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(length) if length else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
                messages = body["messages"]
                if not isinstance(messages, list) or not messages:
                    raise ValueError("messages must be a non-empty list")
                for message in messages:
                    if message.get("role") not in ("user", "assistant", "system"):
                        raise ValueError("bad role")
                    if not isinstance(message.get("content"), str):
                        raise ValueError("content must be a string")
            except Exception as exc:
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                payload = json.dumps({"error": str(exc)}).encode("utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            done = None
            for event in iter_chat_events(args.base_url, args.model, messages):
                if event["type"] == "done":
                    done = event
                    continue
                self._send_event(event)
            row = build_row(args, messages, done, saved_command)
            path = write_row(args.out_dir, row)
            done_event = {
                "type": "done",
                "output": done["output"],
                "ttft_ms": done["ttft_ms"],
                "tpot_ms": done["tpot_ms"],
                "tok_per_s": done["tok_per_s"],
                "error": done["error"],
                "saved": str(path),
            }
            self._send_event(done_event)

        def _send_event(self, event):
            data = "data: " + json.dumps(event) + "\n\n"
            self.wfile.write(data.encode("utf-8"))
            self.wfile.flush()

    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description="Stream one chat turn through the harness clock")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--gpu", default="none")
    parser.add_argument("--context", default=None)
    parser.add_argument("--listen", default="127.0.0.1:8088")
    parser.add_argument("--page", default="chat/index.html")
    parser.add_argument("--out-dir", default="results/chat")
    args = parser.parse_args(argv)
    if args.context in ("", "null"):
        args.context = None
    host, port_s = args.listen.rsplit(":", 1)
    page_bytes = Path(args.page).read_bytes()
    saved_command = list(sys.argv if argv is None else ["python", "-m", "harness.forward", *argv])
    handler = make_handler(args, page_bytes, saved_command)
    server = ThreadingHTTPServer((host, int(port_s)), handler)
    print(json.dumps({"listen": args.listen, "base_url": args.base_url, "model": args.model}), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
