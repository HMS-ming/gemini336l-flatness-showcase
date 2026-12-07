"""Exercise the live preview without opening any physical cameras."""

import http.client
from http.server import ThreadingHTTPServer
from pathlib import Path
from queue import Empty, Queue
import sys
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from calibration_workbench.cameras import Cameras  # noqa: E402
from calibration_workbench.server import make_handler  # noqa: E402
from calibration_workbench.session import CalibrationSession  # noqa: E402


class PreviewPipeline:
    def __init__(self):
        self.frames = Queue()
        self.stopped = False

    def send(self, jpeg, age_ms=0):
        received_at = time.time_ns() // 1000 - age_ms * 1000
        color = SimpleNamespace(get_data=lambda: jpeg, get_system_timestamp_us=lambda: received_at)
        self.frames.put(SimpleNamespace(get_color_frame=lambda: color))

    def wait_for_frames(self, timeout_ms):
        try:
            return self.frames.get(timeout=timeout_ms / 1000)
        except Empty:
            return None

    def stop(self):
        self.stopped = True


class PreviewTests(unittest.TestCase):
    def test_slow_peer_and_detection_do_not_back_up_live_frames(self):
        jpeg = cv2.imencode(".jpg", np.zeros((90, 160, 3), np.uint8))[1].tobytes()
        first, second = PreviewPipeline(), PreviewPipeline()
        devices = SimpleNamespace(get_device_by_serial_number={"a": first, "b": second}.get)
        sdk = SimpleNamespace(Context=lambda: SimpleNamespace(query_devices=lambda: devices))
        stop = threading.Event()
        detecting = threading.Event()
        finish_detection = threading.Event()
        live = [Queue(), Queue()]
        detections = [Queue(), Queue()]
        issues = []

        def detect(*args):
            detecting.set()
            finish_detection.wait(4)
            return {"found": False}

        def on_frame(index, data, captured_at, queue_ms):
            live[index].put((data, captured_at, queue_ms))

        def on_detection(index, result, board, captured_at):
            detections[index].put(captured_at)

        first.send(jpeg + b"old", age_ms=600)
        first.send(jpeg)
        reader = threading.Thread(target=Cameras.preview, daemon=True,
                                  args=(("a", "b"), stop, on_frame, on_detection,
                                        lambda *args: issues.append(args), lambda: object()))
        with (patch("calibration_workbench.cameras._sdk", return_value=sdk),
              patch.object(Cameras, "_open_preview", side_effect=lambda _, device: (device, None)),
              patch.object(Cameras, "_detect_preview", side_effect=detect)):
            reader.start()
            try:
                self.assertTrue(detecting.wait(2))
                data, first_at, _ = live[0].get(timeout=2)
                self.assertEqual(data, jpeg)
                # Windows may give consecutive samples identical monotonic timestamps.
                time.sleep(.04)
                for marker in (b"1", b"2", b"3", b"4"):
                    first.send(jpeg + marker)
                    data, latest_at, queue_ms = live[0].get(timeout=2)
                    self.assertEqual(data, jpeg + marker)
                    self.assertLess(queue_ms, 200)
                self.assertTrue(live[1].empty())
                second.send(jpeg)
                self.assertEqual(live[1].get(timeout=2)[0], jpeg)
                finish_detection.set()
                self.assertEqual(detections[0].get(timeout=2), first_at)
                self.assertLess(first_at, latest_at)
                self.assertEqual(detections[0].get(timeout=2), latest_at)
            finally:
                finish_detection.set()
                stop.set()
                reader.join(timeout=3)
        self.assertFalse(reader.is_alive())
        self.assertTrue(first.stopped and second.stopped)
        self.assertEqual(issues, [])

    def test_stalled_camera_is_reopened_after_it_reappears(self):
        jpeg = b"\xff\xd8mock-jpeg"
        primary, stalled, recovered = PreviewPipeline(), PreviewPipeline(), PreviewPipeline()
        stop = threading.Event()
        live = [Queue(), Queue()]
        issues = Queue()
        attempts = []
        attempts_v2 = 0

        def device_for(serial):
            nonlocal attempts_v2
            attempts.append(serial)
            if serial == "a":
                return primary
            attempts_v2 += 1
            if attempts_v2 == 1:
                return stalled
            if attempts_v2 == 2:
                raise LookupError("device temporarily absent")
            return recovered

        devices = SimpleNamespace(get_device_by_serial_number=device_for)
        sdk = SimpleNamespace(Context=lambda: SimpleNamespace(query_devices=lambda: devices))
        reader = threading.Thread(target=Cameras.preview, daemon=True,
                                  args=(("a", "b"), stop, lambda i, jpeg, *_: live[i].put(jpeg),
                                        lambda *_: None, lambda *args: issues.put(args), lambda: None))
        primary.send(jpeg + b"v1")
        stalled.send(jpeg + b"v2 original")
        with (patch("calibration_workbench.cameras._sdk", return_value=sdk),
              patch("calibration_workbench.cameras.PREVIEW_STALL_SECONDS", .65),
              patch("calibration_workbench.cameras.PREVIEW_RETRY_SECONDS", .08),
              patch.object(Cameras, "_open_preview", side_effect=lambda _, device: (device, None))):
            reader.start()
            try:
                self.assertEqual(live[0].get(timeout=2), jpeg + b"v1")
                self.assertEqual(live[1].get(timeout=2), jpeg + b"v2 original")
                # V1 keeps receiving frames while V2 goes silent.
                for _ in range(5):
                    time.sleep(.14)
                    primary.send(jpeg + b"v1")
                    self.assertEqual(live[0].get(timeout=2), jpeg + b"v1")
                index, issue, retrying = issues.get(timeout=2)
                self.assertEqual(index, 1)
                self.assertIn("未收到彩色帧", issue)
                self.assertTrue(retrying)
                index, issue, _ = issues.get(timeout=2)
                self.assertEqual(index, 1)
                self.assertIn("device temporarily absent", issue)
                recovered.send(jpeg + b"v2 recovered")
                self.assertEqual(live[1].get(timeout=2), jpeg + b"v2 recovered")
                self.assertTrue(stalled.stopped)
                self.assertFalse(primary.stopped)
                self.assertEqual(attempts.count("a"), 1)
                self.assertEqual(attempts.count("b"), 3)
            finally:
                stop.set()
                reader.join(timeout=3)
        self.assertFalse(reader.is_alive())
        self.assertTrue(primary.stopped and recovered.stopped)

    def test_bound_session_can_reconnect_with_a_camera_missing_from_scan(self):
        with TemporaryDirectory() as scratch:
            session = CalibrationSession(Path(scratch))
            session.devices = [{"serial": "a"}]
            pair = {"serials": ["a", "b"]}
            with self.assertRaisesRegex(ValueError, "刚扫描"):
                session.connect(pair)
            session.session = pair
            with patch.object(session, "_start_job", side_effect=lambda _, connect: connect()):
                session.connect(pair)
            self.assertTrue(session.preview_on)
            self.assertEqual(session.serials, ["a", "b"])
            with self.assertRaisesRegex(ValueError, "主辅顺序"):
                session.connect({"serials": ["b", "a"]})

    def test_live_http_returns_latest_or_no_content(self):
        with TemporaryDirectory() as scratch:
            session = CalibrationSession(Path(scratch))
            session.preview_on = True
            with ThreadingHTTPServer(("127.0.0.1", 0), make_handler(session)) as server:
                serving = threading.Thread(target=server.serve_forever)
                serving.start()
                transport = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)

                def request(route):
                    transport.request("GET", route)
                    response = transport.getresponse()
                    return response.status, response.getheader("X-Frame-Id"), response.read()

                try:
                    now = time.monotonic()
                    session._on_frame(0, b"old left", now, 1)
                    session._on_frame(1, b"right", now, 2)
                    session._on_frame(0, b"latest left", now, 3)
                    self.assertEqual(request("/api/live-frame/1?after=1"), (200, "3", b"latest left"))
                    self.assertEqual(request("/api/live-frame/2?after=0"), (200, "2", b"right"))
                    self.assertEqual(request("/api/live-frame/1?after=3"), (204, None, b""))
                    session._stop_preview()
                    self.assertEqual(request("/api/live-frame/1?after=0"), (204, None, b""))
                    self.assertEqual(request("/api/frame/1?v=3"), (200, None, b"latest left"))
                finally:
                    transport.close()
                    session.close()
                    server.shutdown()
                    serving.join()


if __name__ == "__main__":
    unittest.main()
