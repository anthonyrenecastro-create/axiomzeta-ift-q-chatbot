"""Vercel serverless function: run a multi-seed benchmark.

POST /api/benchmark with JSON body {"config": {...}, "seeds": [0,1,2]}
  -> aggregated benchmark JSON (mean final objective / sync / accepted flips).
Seeds default to [0, 1, 2]; keep it small, serverless timeouts apply.

Note: heavy imports are lazy (module-level numpy/scipy hangs Vercel cold start).
"""
import json
import os
import sys
from http.server import BaseHTTPRequestHandler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def to_jsonable(obj):
    import numpy as np  # lazy: see module docstring
    from dataclasses import asdict, is_dataclass  # lazy

    if is_dataclass(obj) and not isinstance(obj, type):
        return {k: to_jsonable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)  # last resort: never let serialization 500 the function


MAX_SEEDS = 5


class handler(BaseHTTPRequestHandler):
    def _send(self, code, payload):
        body = json.dumps(to_jsonable(payload)).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(200, {
            "usage": "POST JSON body {\"config\": {...}, \"seeds\": [0,1,2]} "
                     f"to run a benchmark (max {MAX_SEEDS} seeds).",
        })

    def do_POST(self):
        from src.experiments.adaptive_manifold import Config  # lazy
        from src.experiments.benchmark import run_benchmark  # lazy

        try:
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length) or b"{}")
        except Exception:
            return self._send(400, {"error": "Invalid JSON body."})

        raw = data.get("config", {}) or {}
        unknown = set(raw) - set(Config.__dataclass_fields__)
        if unknown:
            return self._send(400, {"error": f"Unknown config fields: {sorted(unknown)}"})

        seeds = data.get("seeds", [0, 1, 2])
        try:
            seeds = [int(s) for s in seeds][:MAX_SEEDS]
        except Exception:
            return self._send(400, {"error": "seeds must be a list of ints."})
        if not seeds:
            return self._send(400, {"error": "seeds must not be empty."})

        try:
            result = run_benchmark(Config(**raw), seeds=seeds)
        except Exception as exc:  # noqa: BLE001 - surface as JSON
            return self._send(500, {"error": "Benchmark failed.", "detail": str(exc)[:500]})

        self._send(200, result)
