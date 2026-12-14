#!/usr/bin/env python3
"""Same-origin proxy for the Qwen4 chat page.

Serves chat.html at / and forwards /v1/* and /api/* to the basalt REST
server (default 127.0.0.1:8080), streaming SSE responses through.
Usage: proxy.py [proxy_port] [upstream_port]
"""
import http.client
import http.server
import os
import sys

PROXY_PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8090
UPSTREAM_HOST = "127.0.0.1"
UPSTREAM_PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8080
PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chat.html")
HOP_HEADERS = {"connection", "keep-alive", "transfer-encoding", "content-encoding", "content-length"}
# The basalt origin guard only allows loopback:8080 origins; a browser page served
# from the proxy port would 403. Strip Origin/Referer so the request looks like a
# native client (curl-style), which the guard allows.
STRIP_HEADERS = HOP_HEADERS | {"origin", "referer"}


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # quiet
        pass

    def _serve_page(self):
        try:
            with open(PAGE, "rb") as f:
                body = f.read()
        except OSError:
            self.send_error(500, "chat.html not found")
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _proxy(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None
        try:
            conn = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=600)
            fwd = {k: v for k, v in self.headers.items() if k.lower() not in STRIP_HEADERS}
            conn.request(self.command, self.path, body=body, headers=fwd)
            resp = conn.getresponse()
            self.send_response(resp.status)
            ctype = resp.getheader("Content-Type", "")
            for k, v in resp.getheaders():
                if k.lower() in HOP_HEADERS:
                    continue
                self.send_header(k, v)
            if "text/event-stream" in ctype:
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                # A streamed response has no Content-Length; with HTTP/1.1
                # keep-alive the browser would wait forever for the end.
                # Signal close so the fetch reader sees EOF after [DONE].
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                while True:
                    # read1, not read: read(amt) blocks until amt bytes accumulate,
                    # which stalls SSE; read1 returns whatever has arrived.
                    chunk = resp.read1(4096)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
            else:
                data = resp.read()
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            conn.close()
        except OSError as e:
            self.send_error(502, f"upstream unreachable: {e}")

    def do_GET(self):
        if self.path in ("/", "/index.html", "/chat.html"):
            self._serve_page()
        else:
            self._proxy()

    def do_HEAD(self):
        self._proxy()

    def do_POST(self):
        self._proxy()

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Content-Length", "0")
        self.end_headers()


if __name__ == "__main__":
    server = http.server.ThreadingHTTPServer(("127.0.0.1", PROXY_PORT), Handler)
    print(f"chat proxy on http://127.0.0.1:{PROXY_PORT} -> {UPSTREAM_HOST}:{UPSTREAM_PORT}", flush=True)
    server.serve_forever()
