"""
页面服务：给投研小组的演示页面提供静态文件与运行接口。

只用标准库（http.server），不引入 Web 框架：
   课堂演示要「一条命令就能起」，学生机器上不用为它再装依赖。

接口：
   POST /api/team/run    跑一遍投研小组，body: {"live": false, "question": "..."}（问题可省略，省略用默认题）
   GET  /api/samples     示例问题（页面上的按钮）
   GET  /api/health      健康检查

只监听 127.0.0.1：演示服务不对外网开放。

使用方式（在本项目根目录）：
   python serve.py            # http://127.0.0.1:8000/team/
   python serve.py --port 8080
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PAGE_ROOT = (ROOT / "multi_agent" / "page").resolve()
_MIME = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8", ".json": "application/json; charset=utf-8"}


def _safe_error(e: Exception) -> str:
    """把异常压成一句能看的话；顺手抹掉 URL，免得把网关地址带进页面。"""
    text = re.sub(r"https?://\S+", "<地址已隐去>", f"{type(e).__name__}: {e}")
    return text[:240]


class Handler(BaseHTTPRequestHandler):
    server_version = "HarnessLab/1.0"

    def _send_json(self, obj, status: int = 200) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_file(self, path: Path) -> None:
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", _MIME.get(path.suffix, "application/octet-stream"))
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/":
            self.send_response(302)
            self.send_header("Location", "/team/")
            self.end_headers()
            return
        if path == "/api/health":
            self._send_json({"ok": True})
            return
        if path == "/api/samples":
            from multi_agent.run_team import SAMPLE_QUESTIONS
            self._send_json({"samples": SAMPLE_QUESTIONS})
            return
        if path.startswith("/team/"):
            target = (PAGE_ROOT / (path[len("/team/"):] or "index.html")).resolve()
            if (target == PAGE_ROOT or PAGE_ROOT in target.parents) and target.is_file():
                self._send_file(target)
            else:
                self._send_json({"error": "not found"}, 404)
            return
        self._send_json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        try:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}") if length else {}
        except (ValueError, json.JSONDecodeError):
            self._send_json({"error": "请求体不是合法 JSON"}, 400)
            return
        if not isinstance(body, dict):
            self._send_json({"error": "请求体应为 JSON 对象，如 {\"question\": \"...\"}"}, 400)
            return

        if path != "/api/team/run":
            self._send_json({"error": "not found"}, 404)
            return
        if "question" in body and not str(body.get("question") or "").strip():
            self._send_json({"error": "问题不能为空"}, 400)
            return
        try:
            from multi_agent.run_team import run_team
            result = run_team(live=bool(body.get("live")), question=str(body.get("question") or ""))
        except Exception as e:                      # 真模型没配 Key、网关不通都会走到这里
            self._send_json({"error": _safe_error(e)}, 502)
            return
        self._send_json(result)

    def log_message(self, fmt: str, *args) -> None:
        # 只留一行简短的访问记录，不打印请求体（里面可能有用户输入）
        sys.stderr.write(f"[serve] {self.command} {self.path}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="投研小组的演示页面服务")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"演示页面已启动：http://127.0.0.1:{args.port}/team/")
    print("按 Ctrl+C 结束。")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
