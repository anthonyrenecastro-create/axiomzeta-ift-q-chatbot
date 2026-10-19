"""Debug: test POST body reading."""
import json
from http.server import BaseHTTPRequestHandler


class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        log = []
        try:
            length = int(self.headers.get("Content-Length", 0))
            log.append(f"content-length: {length}")
            raw = self.rfile.read(length)
            log.append(f"read {len(raw)} bytes")
            data = json.loads(raw or b"{}")
            log.append(f"parsed keys: {list(data.keys())}")
        except Exception as e:
            log.append(f"FAIL: {e}"[:200])
        body = json.dumps({"log": log}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)
