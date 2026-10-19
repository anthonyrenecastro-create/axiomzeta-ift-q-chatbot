"""Debug: report import status."""
import json
import os
import sys
from http.server import BaseHTTPRequestHandler


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        report = {
            "cwd": os.getcwd(),
            "file": __file__,
            "sys_path_0": sys.path[0],
            "python": sys.version.split()[0],
        }
        # numpy?
        try:
            import numpy
            report["numpy"] = numpy.__version__
        except Exception as e:
            report["numpy"] = f"FAIL: {e}"[:200]
        # src?
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        try:
            from src.experiments.adaptive_manifold import Config
            report["src_import"] = "OK"
        except Exception as e:
            report["src_import"] = f"FAIL: {e}"[:300]
        # list root
        try:
            report["root_files"] = sorted(os.listdir(os.path.join(os.path.dirname(__file__), "..")))[:20]
        except Exception as e:
            report["root_files"] = f"FAIL: {e}"[:100]

        body = json.dumps(report, indent=1).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)
