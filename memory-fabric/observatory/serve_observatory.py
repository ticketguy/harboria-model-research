"""Zero-dependency HTTP + SSE server for Ember Layer-2 Memory Fabric Observatory."""

from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

OBS_DIR = Path(__file__).resolve().parent
DEFAULT_HTML = OBS_DIR / "asi_memory_observatory.html"
DEFAULT_TRACE = OBS_DIR.parent / "results" / "observatory_trace.json"


def make_handler(html_path: Path, trace_path: Path):
    class ObservatoryHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path in ("/", "/observe", "/index.html"):
                body = html_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/api/trace":
                body = trace_path.read_bytes() if trace_path.exists() else b"{}"
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/api/stream":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                try:
                    steps = []
                    if trace_path.exists():
                        steps = json.loads(trace_path.read_text(encoding="utf-8")).get("steps", [])
                    idx = 0
                    while True:
                        if steps:
                            payload = json.dumps({"step_index": idx % len(steps), "step": steps[idx % len(steps)]})
                            frame = f"event: step\ndata: {payload}\n\n".encode("utf-8")
                            self.wfile.write(frame)
                            self.wfile.flush()
                            idx += 1
                        time.sleep(1.5)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

            self.send_response(404)
            self.end_headers()

    return ObservatoryHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve Ember Layer-2 Memory Fabric Observatory")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--html", type=Path, default=DEFAULT_HTML)
    parser.add_argument("--trace", type=Path, default=DEFAULT_TRACE)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.html, args.trace))
    print(f"Ember Layer-2 Observatory serving at http://{args.host}:{args.port}/observe (Ctrl-C to quit)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
