"""Debug: run the exact config that hung."""
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        from src.experiments.adaptive_manifold import Config, run_experiment
        length = int(self.headers.get("Content-Length", 0))
        data = json.loads(self.rfile.read(length) or b"{}")
        raw = data.get("config", {})
        log = [f"config: {raw}"]
        t1 = time.perf_counter()
        try:
            result = run_experiment(Config(**raw))
            log.append(f"run OK: {time.perf_counter()-t1:.1f}s")
        except Exception as e:
            log.append(f"run FAIL: {e}"[:300])
        body = json.dumps({"log": log}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)
