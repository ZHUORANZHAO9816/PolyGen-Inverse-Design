"""Loopback-only experiment viewer; never accepts arbitrary paths or commands."""
import argparse
import json
import math
import re
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

from polygen.evaluation.generation import generate
from polygen.evaluation.report import build_report, gallery

LOCK = threading.Lock()
MODELS = {"toy": ("checkpoints/conditional_best.pt", "checkpoints/property_predictors"),
          "real": ("checkpoints/real_conditional_best.pt", "checkpoints/real_property_predictors")}


class Handler(BaseHTTPRequestHandler):
    def respond(self, code, data, content_type="application/json; charset=utf-8", download_name=None):
        payload = json.dumps(data, allow_nan=False).encode() if isinstance(data, dict) else data
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("X-Content-Type-Options", "nosniff")
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/":
            self.respond(200, Path("results/report.html").read_bytes(), "text/html; charset=utf-8")
        elif url.path == "/api/status":
            self.respond(200, {"ready": True, "models": [m for m, (p, _) in MODELS.items() if Path(p).exists()]})
        elif url.path == "/api/download":
            name = parse_qs(url.query).get("id", [""])[0]
            if not re.fullmatch(r"demo_[0-9a-f]{32}\.csv", name):
                self.respond(400, {"error": "Invalid run id"}); return
            path = Path("results/generations") / name
            if not path.exists():
                self.respond(404, {"error": "Run not found"}); return
            self.respond(200, path.read_bytes(), "text/csv; charset=utf-8", name)
        else:
            self.respond(404, {"error": "Not found"})

    def do_POST(self):
        if self.path != "/api/generate":
            self.respond(404, {"error": "Not found"}); return
        origin = self.headers.get("Origin")
        if origin and urlparse(origin).netloc != self.headers.get("Host"):
            self.respond(403, {"error": "Only same-origin requests are allowed"}); return
        if self.headers.get_content_type() != "application/json":
            self.respond(415, {"error": "Send application/json"}); return
        if not LOCK.acquire(blocking=False):
            self.respond(409, {"error": "已有生成任务运行，请稍后重试"}); return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 8192:
                raise ValueError("Invalid request size")
            payload = json.loads(self.rfile.read(length))
            mode, n = payload.get("mode", "toy"), payload.get("n", 100)
            if mode not in MODELS or isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 300:
                raise ValueError("模型须为 toy/real，数量须为 1–300 的整数")
            targets = payload.get("targets", {})
            if not targets or set(targets)-{"Tg", "FFV", "Tc", "Density", "Rg"}:
                raise ValueError("Invalid target properties")
            targets = {k: float(v) for k, v in targets.items()}
            if not all(math.isfinite(v) for v in targets.values()):
                raise ValueError("Targets must be finite")
            checkpoint, oracle = MODELS[mode]
            filename = f"demo_{uuid.uuid4().hex}.csv"
            frame, metrics = generate(checkpoint, n, targets, f"results/generations/{filename}", oracle)
            self.respond(200, {"metrics": metrics, "gallery": gallery(frame), "download": f"/api/download?id={filename}"})
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            self.respond(400, {"error": str(exc)})
        except Exception as exc:
            self.respond(500, {"error": str(exc)})
        finally:
            LOCK.release()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8765)
    a = p.parse_args()
    build_report()
    server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"PolyGen demo: http://127.0.0.1:{a.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
