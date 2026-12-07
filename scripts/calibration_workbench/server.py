"""Run the stereo calibration workbench on the local computer."""

import argparse
from contextlib import contextmanager
import json
import os
import re
import shutil
from tempfile import TemporaryFile
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .board_import import MAX_BOARD_FILE, import_board
from .depth_preview import ROLES, roi_validity
from .plate_tags import plate_tags_available
from .session import BusyError, CalibrationSession, select_version



ROOT = Path(__file__).resolve().parents[2]
WEB = Path(__file__).with_name("ui")
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/workflow.js": ("workflow.js", "text/javascript; charset=utf-8"),
    "/history.js": ("history.js", "text/javascript; charset=utf-8"),
    "/flatness-demo.js": ("flatness-demo.js", "text/javascript; charset=utf-8"),
    "/plate-tags.pdf": ("plate-tags.pdf", "application/pdf"),
    "/favicon.png": ("favicon.png", "image/png"),
}
RESULT_FILES = re.compile(r"stereo(?:_fit_only)?\.json|(?:depth_scale|alignment)_web\.json|(?:matte_plate|depth_holdout)_\d+\.json")


def make_handler(session):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 15

        def log_message(self, *_):
            pass

        def handle_one_request(self):
            """浏览器关闭页面时的连接重置属于正常收尾，不打印堆栈。"""
            try:
                super().handle_one_request()
            except (ConnectionResetError, ConnectionAbortedError):
                self.close_connection = True

        def send_body(self, status, data=b"", content_type="application/json; charset=utf-8", headers=None, *, length=None):
            self.send_response(status)
            if status not in (204, 304):
                self.send_header("Content-Length", str(len(data) if length is None else length))
                self.send_header("Content-Type", content_type)
            if self.close_connection:
                self.send_header("Connection", "close")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; img-src 'self' blob:; style-src 'self'; "
                             "frame-ancestors 'none'; object-src 'none'; base-uri 'none'")
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            try:
                self.end_headers()
                if length is not None:
                    shutil.copyfileobj(data, self.wfile, length=256 * 1024)
                elif data:
                    self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
                self.close_connection = True

        def json_body(self, status, payload):
            self.send_body(status, json.dumps(payload, ensure_ascii=False, allow_nan=False).encode())

        def send_state(self):
            self.json_body(200, {
                **session.state(),
                "showcase_mode": True,
                "board_import": True,
                "quality_feature": True,
                "landmark_feature": True,
                "live_frame_feature": True,
                "plate_tags": plate_tags_available(),
                "plate_auto_region": True,
                "scale_auto_region": True,
            })

        def local_request(self):
            port = self.server.server_port
            approved = {f"127.0.0.1:{port}", f"localhost:{port}"}
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            if host not in approved or (origin and origin != f"http://{host}"):
                self.json_body(403, {"error": "请从本机地址打开标定工作台。"})
                return False
            return True

        def do_GET(self):
            if not self.local_request():
                return
            url = urlsplit(self.path)
            path = url.path
            try:
                if path in ASSETS:
                    filename, mime = ASSETS[path]
                    self.send_body(200, (WEB / filename).read_bytes(), mime)
                elif path == "/api/state":
                    self.send_state()
                elif path == "/api/history":
                    self.json_body(200, session.history())
                elif path in ("/api/live-frame/1", "/api/live-frame/2"):
                    value = parse_qs(url.query).get("after", ["0"])[0]
                    if not re.fullmatch(r"[0-9]{1,16}", value):
                        self.json_body(400, {"error": "无效的预览帧编号。"})
                        return
                    jpeg, frame = session.live_frame_after(int(path[-1])-1, int(value))
                    if jpeg is None:
                        self.send_body(204)
                    else:
                        self.send_body(200, jpeg, "image/jpeg", {"X-Frame-Id": frame})
                elif path in ("/api/frame/1", "/api/frame/2"):
                    jpeg, frame = session.frame(int(path[-1])-1)
                    if jpeg is None:
                        self.send_body(204)
                    elif self.headers.get("If-None-Match") == f'"{frame}"':
                        self.send_body(304, headers={"ETag": f'"{frame}"'})
                    else:
                        self.send_body(200, jpeg, "image/jpeg", {"ETag": f'"{frame}"'})
                elif path.startswith("/api/history/"):
                    parts = path.split("/")
                    if len(parts) != 5 or parts[4] not in ("1", "2"):
                        raise FileNotFoundError
                    jpeg = session.history_image(parts[3], int(parts[4])-1)
                    if jpeg is None:
                        raise FileNotFoundError
                    self.send_body(200, jpeg, "image/jpeg")
                elif path.startswith("/api/flatness/"):
                    parts = path.split("/")
                    # /api/flatness/<sid>/baseline/<role>.png
                    # /api/flatness/<sid>/specimen/<item_id>/preview/<role>.png
                    # /api/flatness/<sid>/specimen/<item_id>/{2d.png,3d.png,grid.csv,report.json}
                    if len(parts) < 5:
                        raise FileNotFoundError
                    sid = parts[3]
                    if parts[4:] == ["baseline", "V1_color.jpg"]:
                        artifact = session.flatness_demos.artifact(sid, "baseline_color")
                        self.send_body(200, artifact.read_bytes(), "image/jpeg")
                    elif len(parts) == 6 and parts[4] == "baseline" and parts[5].endswith(".png"):
                        role = parts[5].removesuffix(".png")
                        artifact = session.flatness_demos.artifact(sid, "baseline_preview", role)
                        self.send_body(200, artifact.read_bytes(), "image/png")
                    elif len(parts) == 8 and parts[4] == "specimen" and parts[6] == "preview" and parts[7].endswith(".png"):
                        role = parts[7].removesuffix(".png")
                        artifact = session.flatness_demos.artifact(sid, "specimen_preview", parts[5], role)
                        self.send_body(200, artifact.read_bytes(), "image/png")
                    elif len(parts) == 7 and parts[4] == "specimen":
                        item_id, name = parts[5], parts[6]
                        kinds = {"2d.png": ("chart_2d", "image/png", False),
                                 "3d.png": ("chart_3d", "image/png", False),
                                 "grid.csv": ("grid_csv", "text/csv; charset=utf-8", True),
                                 "report.json": ("report_json", "application/json; charset=utf-8", True),
                                 "V1_color.jpg": ("specimen_color", "image/jpeg", False)}
                        if name not in kinds:
                            raise FileNotFoundError
                        kind, mime, attach = kinds[name]
                        artifact = session.flatness_demos.artifact(sid, kind, item_id)
                        headers = {"Content-Disposition": f'attachment; filename="{item_id}_{name}"'} if attach else None
                        self.send_body(200, artifact.read_bytes(), mime, headers)
                    else:
                        raise FileNotFoundError
                elif path.startswith("/api/result/"):
                    parts = path.split("/")
                    if len(parts) != 5 or not RESULT_FILES.fullmatch(parts[4]):
                        raise FileNotFoundError
                    version, filename = select_version(parts[3]), parts[4]
                    report = session.result_root / version / filename
                    self.send_body(200, report.read_bytes(), headers={
                        "Content-Disposition": f'attachment; filename="{filename}"',
                    })
                else:
                    raise FileNotFoundError
            except (FileNotFoundError, ValueError):
                self.json_body(404, {"error": "没有找到该页面或文件。"})

        def payload(self):
            if self.headers.get_content_type() != "application/json":
                raise ValueError("请求须使用 JSON。")
            size = int(self.headers.get("Content-Length", 0))
            if not 1 <= size <= 4096:
                raise ValueError("请求数据长度无效。")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("请求数据必须为对象。")
            return data

        def import_board_file(self):
            if self.headers.get_content_type() != "application/octet-stream":
                raise ValueError("请通过棋盘文件导入控件上传。")
            size = int(self.headers.get("Content-Length", 0))
            if not 1 <= size <= MAX_BOARD_FILE:
                raise ValueError("请选一个不超过 12 MB 的非空文件。")
            self.connection.settimeout(12)
            payload = self.rfile.read(size)
            if len(payload) != size:
                raise ValueError("文件未传输完整，请重新导入。")
            self.json_body(200, import_board(payload))

        def do_POST(self):
            self.close_connection = True
            if not self.local_request():
                return
            path = urlsplit(self.path).path
            if path == "/api/import-board":
                try:
                    self.import_board_file()
                except (OSError, ValueError) as exc:
                    self.json_body(400, {"error": str(exc)})
                return
            actions = {
                "/api/scan": lambda data: session.scan(),
                "/api/connect": session.connect,
                "/api/disconnect": lambda data: session.disconnect(),
                "/api/session": session.new,
                "/api/leave": lambda data: session.leave(),
                "/api/resume": session.resume,
                "/api/capture": lambda data: session.capture(),
                "/api/flatness/new": session.flatness_new,
                "/api/flatness/board-region": session.flatness_board_region,
                "/api/flatness/baseline": session.flatness_baseline,
                "/api/flatness/baseline-roi": session.flatness_baseline_roi,
                "/api/flatness/specimen": session.flatness_specimen,
                "/api/flatness/specimen-roi": session.flatness_specimen_roi,
                "/api/flatness/specimen-auto-box": session.flatness_specimen_auto_box,
                "/api/flatness/delete": session.flatness_delete,
                "/api/solve": lambda data: session.solve(),
                "/api/plate": session.measure_plate,
                "/api/plate/landmarks": session.find_plate_landmarks,
                "/api/plate/region": session.find_plate_region,
                "/api/plate/reset": lambda data: session.reset_plate(),
                "/api/scale": session.measure_scale,
                "/api/scale/region": session.find_scale_region,
            }
            if path not in actions:
                self.json_body(404, {"error": "没有找到该操作。"})
                return
            try:
                result = actions[path](self.payload())
                if path in ("/api/plate/landmarks", "/api/plate/region", "/api/scale/region",
                            "/api/flatness/board-region"):
                    self.json_body(200, result)
                else:
                    self.send_state()
            except BusyError as exc:
                self.json_body(409, {"error": str(exc)})
            except (TypeError, ValueError, OSError) as exc:
                self.json_body(400, {"error": str(exc)})

    return Handler


@contextmanager
def single_workbench(lock_file):
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    with lock_file.open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise SystemExit("本项目已有标定工作台在运行，请打开该工作台。") from exc
        yield


def main():
    parser = argparse.ArgumentParser(description="Gemini 双机标定网页")
    parser.add_argument("--port", type=int, default=8768, help="本地端口")
    parser.add_argument("--open", action=argparse.BooleanOptionalAction, default=False, help="同时在默认浏览器打开")
    args = parser.parse_args()
    session = CalibrationSession(ROOT)

    with (single_workbench(ROOT / "data" / ".calibration_web.lock"),
          ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(session)) as server):
        address = f"http://127.0.0.1:{server.server_port}/"
        print(f"标定工作台 {address}", flush=True)
        if args.open:
            webbrowser.open(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            session.close()


if __name__ == "__main__":
    main()
