"""The published build carries no research routes and no research state."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from calibration_workbench.server import make_handler  # noqa: E402
from calibration_workbench.session import CalibrationSession  # noqa: E402


def _http_request(url: str, *, method: str = "GET", body: dict | None = None) -> tuple[int, str]:
    headers = {}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


class TestPublishedBuild(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.session = CalibrationSession(self.root)
        self.addCleanup(self.session.close)

    def test_state_has_no_research_capabilities(self) -> None:
        self.assertTrue(self.session.showcase_mode)
        for attribute in ("experiments", "experiment_imports", "depth_checks", "noise_calib"):
            self.assertFalse(hasattr(self.session, attribute), msg=attribute)

        state = self.session.state()
        self.assertTrue(state["showcase_mode"])
        self.assertFalse(state["calibration_accepted"])
        for key in (
            "experiment",
            "experiment_mode",
            "experiment_allowed",
            "single_experiment_allowed",
            "warmup_comparison",
            "depth_check",
            "noise_calib",
            "flatness_reusable_pose",
        ):
            self.assertNotIn(key, state, msg=key)
        self.assertEqual(self.session.history(), [])

    def test_research_routes_are_absent(self) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.session))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_port}"

        status, body = _http_request(f"{base}/api/state")
        self.assertEqual(status, 200)
        payload = json.loads(body)
        self.assertTrue(payload["showcase_mode"])
        self.assertTrue(payload["board_import"])

        for get_path in (
            "/api/experiment-imports",
            "/api/experiment/2026-12-07_x/report.md",
            "/api/depth-check/20261207_000000_000000_aaaaaaaa/V1/depth.png",
            "/api/noise-calib/20261207_000000_000000_aaaaaaaa/model/V1.png",
        ):
            st, _ = _http_request(f"{base}{get_path}")
            self.assertEqual(st, 404, msg=f"GET {get_path} should be 404")

        for post_path in (
            "/api/noise-calib/new",
            "/api/depth-check",
            "/api/plate/refine",
            "/api/flatness/reuse-baseline",
            "/api/experiment/pose",
        ):
            st, _ = _http_request(f"{base}{post_path}", method="POST", body={})
            self.assertEqual(st, 404, msg=f"POST {post_path} should be 404")


if __name__ == "__main__":
    unittest.main()
