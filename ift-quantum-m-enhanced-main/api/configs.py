"""Vercel serverless function: list the preset experiment configs.

GET /api/configs -> {"configs": {"fixed_control": {...}, ...}}
"""
import json
import os
from http.server import BaseHTTPRequestHandler

CONFIG_DIR = os.path.join(os.path.dirname(__file__), "..", "configs")


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        configs = {}
        try:
            for fname in sorted(os.listdir(CONFIG_DIR)):
                if fname.endswith(".json"):
                    with open(os.path.join(CONFIG_DIR, fname)) as fh:
                        configs[fname[:-5]] = json.load(fh)
        except Exception as exc:  # noqa: BLE001
            body = json.dumps({"error": str(exc)[:200]}).encode()
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
            return

        body = json.dumps({"configs": configs}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
