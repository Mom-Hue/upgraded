# -*- coding: utf-8 -*-
"""番茄小说简介爆款潜力预测器 —— 本地网页版。

启动： python web.py
浏览器打开： http://127.0.0.1:8765
"""
import argparse
import json
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import joblib
from predict import explain

BASE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--open", action="store_true", help="启动后自动打开浏览器")
    args = ap.parse_args()

    model_path = os.path.join(BASE, "model.joblib")
    if not os.path.exists(model_path):
        sys.exit("找不到模型，请先运行 train.py")
    bundle = joblib.load(model_path)

    samples_path = os.path.join(BASE, "samples.json")
    samples = {}
    if os.path.exists(samples_path):
        with open(samples_path, "r", encoding="utf-8") as f:
            samples = json.load(f)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, payload: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def _json(self, code, obj):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                with open(os.path.join(BASE, "index.html"), "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
            elif path == "/samples":
                self._json(200, samples)
            elif path == "/meta":
                self._json(200, {"config": bundle.get("config", {}), "samples": samples})
            else:
                self._json(404, {"error": "页面不存在"})

        def do_POST(self):
            path = urlparse(self.path).path
            if path != "/predict":
                self._json(404, {"error": "接口不存在"})
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                data = json.loads(self.rfile.read(length).decode("utf-8"))
                text = str(data.get("text", ""))
                if not text.strip():
                    self._json(400, {"error": "简介内容为空"})
                    return
                result = explain(text, bundle)
                self._json(200, result)
            except Exception as e:
                self._json(500, {"error": f"预测失败：{e}"})

        def log_message(self, fmt, *args):
            pass

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}"
    print(f"番茄简介爆款潜力预测器已启动：{url}")
    print("按 Ctrl+C 停止服务")
    sys.stdout.flush()
    if args.open:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
