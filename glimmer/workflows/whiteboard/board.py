import json
import hashlib
import os
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer

os.chdir(Path(__file__).resolve().parent)
state = Path("board.json")

def version(data):
    return hashlib.sha256(data).hexdigest()

class Board(BaseHTTPRequestHandler):
    timeout = 3

    def log_request(self, code="-", size="-"):
        if code != 304:
            super().log_request(code, size)

    def send(self, data, mime="application/json", status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("ETag", version(data))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            self.send(Path("index.html").read_bytes(), "text/html")
        elif self.path == "/board":
            data = state.read_bytes()
            if self.headers.get("If-None-Match") == version(data):
                self.send(b"", status=304)
            else:
                self.send(data)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/board" or self.headers.get("Content-Type") != "application/json":
            return self.send_error(400)
        size = int(self.headers.get("Content-Length", 0))
        if not 0 < size <= 16000000:
            return self.send_error(413)
        data = self.rfile.read(size)
        try:
            pages = json.loads(data)
            assert isinstance(pages, list) and pages
            for page in pages:
                assert isinstance(page["items"], list) and isinstance(page["name"], str)
        except (ValueError, TypeError, KeyError, AssertionError):
            return self.send_error(400)
        old = state.read_bytes()
        if self.headers.get("If-Match") != version(old):
            return self.send(old, status=409)
        Path("previous.json").write_bytes(old)
        tmp = Path("board.tmp")
        tmp.write_bytes(data)
        tmp.replace(state)
        self.send(data)

if __name__ == "__main__":
    HTTPServer(("127.0.0.1", 7313), Board).serve_forever()
