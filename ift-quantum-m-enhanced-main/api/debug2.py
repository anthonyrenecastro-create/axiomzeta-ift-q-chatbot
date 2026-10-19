"""Debug: time each phase of an experiment run."""
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        log = []
        t0 = time.perf_counter()

        try:
            from src.experiments.adaptive_manifold import Config, run_experiment
            log.append(f"import: {time.perf_counter()-t0:.1f}s")
        except Exception as e:
            log.append(f"import FAIL: {e}"[:200])

        try:
            t1 = time.perf_counter()
            cfg = Config(nx=2, ny=2, steps=5, seed=1, topology_mode="fixed")
            result = run_experiment(cfg)
            log.append(f"run (2x2, 5 steps, fixed): {time.perf_counter()-t1:.1f}s")
            log.append(f"result keys: {len(result)}")
        except Exception as e:
            log.append(f"run FAIL: {e}"[:300])

        body = json.dumps({"log": log}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)
