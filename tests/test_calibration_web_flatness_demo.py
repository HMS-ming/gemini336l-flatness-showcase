"""Tests for standalone physical specimen flatness inspection demo."""

from __future__ import annotations

import base64
import http.client
import json
import sys
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from calibration_workbench.flatness_demo import (  # noqa: E402
    FlatnessDemos,
    analyze_specimen,
    detect_specimen_box,
    fit_baseline_plane,
    plot_flatness_2d,
    plot_flatness_3d,
)
from calibration_workbench.server import make_handler  # noqa: E402
from calibration_workbench.session import CalibrationSession  # noqa: E402


INTR_SYNTH = {
    "width": 160,
    "height": 120,
    "fx": 300.0,
    "fy": 300.0,
    "cx": 80.0,
    "cy": 60.0,
}


def _write_depth_dir(
    folder: Path,
    z_map: np.ndarray,
    *,
    serial: str = "SN_V1",
    valid_mask: np.ndarray | None = None,
    noise_sigma: float = 0.03,
    seed: int = 1,
):
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    n_frames = 15
    stack = z_map[None, :, :] + rng.normal(0.0, noise_sigma, size=(n_frames, *z_map.shape))
    stack = stack.astype(np.float32)
    valid = np.isfinite(stack) & (stack >= 200.0) & (stack <= 1500.0)
    if valid_mask is not None:
        valid &= valid_mask[None, :, :]
        stack = np.where(valid, stack, 0.0).astype(np.float32)
    np.save(folder / "depth_stack.npy", stack)
    np.save(folder / "valid_stack.npy", valid)
    meta = {
        "intrinsics": dict(INTR_SYNTH),
        "device": {"serial": serial, "firmware": "1.8.10"},
        "depth_scale_mm": 1.0,
        "depth_mode": "Default",
        "extra": {
            "noise_removal_filter": True,
            "warmup_seconds": 20.1,
            "warmup_discarded_depth_frames": 600,
            "temperature_after_C": 33.5,
        },
    }
    (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")


def _make_specimen_maps(*, occlude_right_half_in_v1: bool = False):
    h, w = INTR_SYNTH["height"], INTR_SYNTH["width"]
    v, u = np.mgrid[:h, :w]
    x_mm = (u - INTR_SYNTH["cx"]) * 445.0 / INTR_SYNTH["fx"]
    y_mm = (v - INTR_SYNTH["cy"]) * 445.0 / INTR_SYNTH["fy"]
    # 5 mm 厚板，在 x > 28, |y| < 12 有一处 2.6 mm 局部鼓包
    bump = 2.6 * np.exp(-(((x_mm - 34.0) ** 2 + y_mm ** 2) / (2.0 * 7.5 ** 2)))
    z_spec = 445.0 - bump
    v1_valid = np.ones((h, w), dtype=bool)
    if occlude_right_half_in_v1:
        v1_valid &= x_mm < 15.0
    return z_spec, v1_valid


class FakeFlatnessCamera:
    def __init__(self):
        self.mode = "baseline"
        self.seed = 10
        image = np.zeros((INTR_SYNTH["height"], INTR_SYNTH["width"], 3), dtype=np.uint8)
        image[:, 90:, 1] = 255
        self.jpeg = cv2.imencode(".jpg", image)[1].tobytes()

    def capture_plate(self, serial, root, capture_id, progress=None):
        self.seed += 1
        folder = root / "raw" / capture_id
        h, w = INTR_SYNTH["height"], INTR_SYNTH["width"]
        if self.mode == "baseline":
            z_map = np.full((h, w), 450.0, dtype=np.float32)
            _write_depth_dir(folder, z_map, serial=serial, noise_sigma=0.02, seed=self.seed)
        else:
            z_spec, v1_valid = _make_specimen_maps(occlude_right_half_in_v1=("left" in serial))
            _write_depth_dir(folder, z_spec.astype(np.float32), serial=serial,
                             valid_mask=v1_valid if "left" in serial else None,
                             noise_sigma=0.03, seed=self.seed)
        return folder

    def preview(self, serials, stop, frame, detection, error, board):
        for index in range(len(serials)):
            frame(index, self.jpeg, time.monotonic(), 0.0)


class TestFlatnessDemo(unittest.TestCase):
    def test_baseline_and_warped_specimen_three_rules_and_plots(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h, w = INTR_SYNTH["height"], INTR_SYNTH["width"]
            base_dir = root / "base_V1"
            _write_depth_dir(base_dir, np.full((h, w), 450.0, dtype=np.float32), seed=1)

            baseline = fit_baseline_plane(base_dir, [0.20, 0.20, 0.80, 0.80])
            self.assertAlmostEqual(baseline["z_mm"], 450.0, delta=0.5)
            self.assertLess(baseline["pv_mm"], 0.3)

            z_spec, _ = _make_specimen_maps(occlude_right_half_in_v1=False)
            spec_v1 = root / "spec_V1"
            _write_depth_dir(spec_v1, z_spec.astype(np.float32), seed=2)

            summary, grids = analyze_specimen(
                {"V1": spec_v1},
                baseline,
                [0.20, 0.20, 0.80, 0.80],
                transform_v2_to_v1=None,
                tolerance_mm=1.0,
                nominal_thickness_mm=5.0,
            )
            p1 = summary["views"]["primary"]
            self.assertAlmostEqual(p1["height_median_mm"], 5.0, delta=0.3)
            self.assertAlmostEqual(p1["thickness_err_mm"], 0.0, delta=0.3)
            self.assertGreater(p1["pv_mm"], 2.0)
            self.assertGreater(p1["over_tol_cells"], 0)
            rules = p1["rules"]
            self.assertFalse(rules["segmented"])
            self.assertTrue(rules["disagreement"] or not rules["overall"])

            out_2d = root / "2d.png"
            out_3d = root / "3d.png"
            plot_flatness_2d(summary, grids, out_2d)
            plot_flatness_3d(summary, grids, out_3d)
            self.assertTrue(out_2d.read_bytes().startswith(b"\x89PNG"))
            self.assertTrue(out_3d.read_bytes().startswith(b"\x89PNG"))

    def test_session_workflow_dual_merge_roi_delete_and_http(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cam = FakeFlatnessCamera()
            session = CalibrationSession(root, cam)
            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(session))
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                session.devices = [{"serial": "left"}, {"serial": "right"}]
                session.connect({"serials": ["left", "right"]})
                session.worker.join(3)
                session.preview_thread.join(3)

                # 模拟一个已验收双机标定轮次，提供单位阵 T_depth1_depth2
                ver = "2026-12-05_web_test"
                res_dir = root / "data" / "calib" / ver
                res_dir.mkdir(parents=True)
                (res_dir / "stereo_fit_only.json").write_text(
                    json.dumps({"T_depth1_depth2": np.eye(4).ravel().tolist()}), encoding="utf-8"
                )
                session.session = {"version": ver, "serials": ["left", "right"], "board": {"cols": 9, "rows": 6, "square_mm": 25.0}, "captures": []}
                for role in ("V1", "V2"):
                    factory_dir = session._paths(ver)[0] / role
                    factory_dir.mkdir(parents=True)
                    (factory_dir / "intrinsics_factory.json").write_text(json.dumps({
                        "rgb_intrinsic": INTR_SYNTH,
                        "transform_d2c": {"R": np.eye(3).tolist(), "t_mm": [30, 0, 0]},
                    }), encoding="utf-8")
                session.stereo = {"holdout_pos_err_mm": 0.3, "holdout_rot_err_deg": 0.1, "n_poses_used": 10, "n_poses_fit": 7, "n_poses_holdout": 3}
                session.plate = {"pass": True, "validated_pose_count": 3, "p95_mm": 1.2}
                session.scale = {"result": {"pass": True, "views": [{"pass": True}, {"pass": True}]}}

                def req(method, path, body=None):
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    headers = {"Host": f"127.0.0.1:{port}"}
                    raw = None
                    if body is not None:
                        headers["Content-Type"] = "application/json"
                        raw = json.dumps(body).encode("utf-8")
                    conn.request(method, path, body=raw, headers=headers)
                    resp = conn.getresponse()
                    data = resp.read()
                    conn.close()
                    return resp.status, data

                st_js, js_body = req("GET", "/flatness-demo.js")
                self.assertEqual(st_js, 200)
                self.assertIn(b"flatnessDemoUI", js_body)

                st_new, _ = req("POST", "/api/flatness/new", {"note": "demo"})
                self.assertEqual(st_new, 200)

                cam.mode = "baseline"
                polygon = [[0.48, 0.24], [0.75, 0.24], [0.83, 0.76], [0.38, 0.76]]
                with patch("calibration_workbench.session.detect_plate_region",
                           return_value={"rois": [polygon, polygon], "visible_corners": [4, 4]}) as detector:
                    status, raw_candidate = req("POST", "/api/flatness/board-region", {"view_mode": "dual"})
                    self.assertEqual(status, 200)
                    candidate = json.loads(raw_candidate)
                    self.assertEqual(candidate["rois"], [polygon, polygon])
                    self.assertEqual([base64.b64decode(jpeg) for jpeg in candidate["jpeg"]], [cam.jpeg, cam.jpeg])
                    self.assertIsNone(session.latest_flatness_demo.get("baseline"))
                    st_b, _ = req("POST", "/api/flatness/baseline", {"view_mode": "dual", "auto_board": True})
                    self.assertEqual(st_b, 200)
                    session.worker.join(5)
                    session.preview_thread.join(5)
                    self.assertEqual(detector.call_count, 2)
                    self.assertEqual(len(detector.call_args.args[0]), 2)

                cam.mode = "specimen"
                st_s, _ = req("POST", "/api/flatness/specimen", {
                    "view_mode": "dual", "name": "局部鼓包试板", "tolerance_mm": 1.0, "nominal_thickness_mm": 5.0
                })
                self.assertEqual(st_s, 200)
                session.worker.join(5)
                session.preview_thread.join(5)

                _, state_raw = req("GET", "/api/state")
                state = json.loads(state_raw.decode("utf-8"))
                self.assertTrue(state["flatness_dual_ready"])
                self.assertIsNone(state["flatness_error"])
                fd = state["flatness_demo"]
                sid = fd["id"]
                item = fd["specimens"][0]
                iid = item["id"]
                self.assertEqual(fd["baseline"]["color_preview"], "aligned")
                self.assertEqual(fd["baseline"]["board_face"], "back")
                self.assertEqual(len(fd["baseline"]["outline"]), 4)
                self.assertEqual(item["outline"], fd["baseline"]["outline"])
                # The full trapezoidal footprint shifts left by 20 px in depth coordinates.
                self.assertAlmostEqual((fd["baseline"]["box"][0] + fd["baseline"]["box"][2]) / 2,
                                       (0.38 + 0.83) / 2 - 20 / INTR_SYNTH["width"], delta=0.02)
                self.assertLess(fd["baseline"]["n_points"], 0.20 * INTR_SYNTH["width"] * INTR_SYNTH["height"])
                self.assertEqual(item["color_preview"], "aligned")
                for color_path in ("baseline/V1_color.jpg", f"specimen/{iid}/V1_color.jpg"):
                    st_color, jpeg = req("GET", f"/api/flatness/{sid}/{color_path}")
                    self.assertEqual(st_color, 200)
                    preview = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                    self.assertEqual(preview.shape[:2], (INTR_SYNTH["height"], INTR_SYNTH["width"]))
                    # At 450 mm, a 30 mm D2C translation shifts the RGB transition 20 px to the left.
                    self.assertGreater(preview[60, 76, 1], 200)
                    self.assertLess(preview[60, 55, 1], 30)
                st_base_roi, raw_base_roi = req("POST", "/api/flatness/baseline-roi", {
                    "session_id": sid, "box": [0.23, 0.23, 0.77, 0.77],
                })
                self.assertEqual(st_base_roi, 200)
                self.assertEqual(json.loads(raw_base_roi)["flatness_demo"]["baseline"]["color_preview"], "aligned")
                # V1 遮挡了右侧，dual 补全后覆盖率显著更高
                self.assertGreater(item["views"]["dual"]["coverage"], item["views"]["primary"]["coverage"])

                st_2d, png_2d = req("GET", f"/api/flatness/{sid}/specimen/{iid}/2d.png")
                st_3d, png_3d = req("GET", f"/api/flatness/{sid}/specimen/{iid}/3d.png")
                st_csv, csv_b = req("GET", f"/api/flatness/{sid}/specimen/{iid}/grid.csv")
                self.assertEqual(st_2d, 200)
                self.assertEqual(st_3d, 200)
                self.assertEqual(st_csv, 200)
                self.assertTrue(png_2d.startswith(b"\x89PNG"))
                self.assertTrue(png_3d.startswith(b"\x89PNG"))
                self.assertIn(b"d_flat_mm", csv_b)
                self.assertEqual(len(csv_b.splitlines()) - 1,
                                 sum(view["n_cells"] for view in item["views"].values()))

                st_roi, state_roi_raw = req("POST", "/api/flatness/specimen-roi", {
                    "session_id": sid, "item_id": iid,
                    "tolerance_mm": 0.8, "nominal_thickness_mm": None,
                })
                self.assertEqual(st_roi, 200)
                state_after_roi = json.loads(state_roi_raw.decode("utf-8"))
                item_after_roi = state_after_roi["flatness_demo"]["specimens"][0]
                self.assertEqual(item_after_roi["color_preview"], "aligned")
                self.assertEqual(item_after_roi["outline"], item["outline"])
                self.assertIsNone(item_after_roi["nominal_thickness_mm"])
                self.assertIsNone(item_after_roi["views"]["dual"]["thickness_err_mm"])

                st_auto, _ = req("POST", "/api/flatness/specimen-auto-box", {
                    "session_id": sid, "item_id": iid, "tolerance_mm": 0.9,
                })
                self.assertEqual(st_auto, 200)

                st_del, _ = req("POST", "/api/flatness/delete", {"session_id": sid, "item_id": iid})
                self.assertEqual(st_del, 200)

                with self.assertRaises(FileNotFoundError):
                    session.flatness_demos.artifact("../bad", "chart_2d", iid)
            finally:
                server.shutdown()
                server.server_close()
                session.close()

    def test_auto_box_specimen_and_clear_thickness(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h, w = INTR_SYNTH["height"], INTR_SYNTH["width"]
            base_dir = root / "base_V1"
            _write_depth_dir(base_dir, np.full((h, w), 450.0, dtype=np.float32), seed=3)
            baseline = fit_baseline_plane(base_dir, [0.15, 0.15, 0.85, 0.85])

            # 仅中央 [0.25..0.75, 0.25..0.75] 放置一块 6 mm 厚待测板，其余为空台面
            z_plate = np.full((h, w), 450.0, dtype=np.float32)
            r0, r1 = int(0.25 * h), int(0.75 * h)
            c0, c1 = int(0.25 * w), int(0.75 * w)
            z_plate[r0:r1, c0:c1] = 444.0
            spec_dir = root / "spec_plate_V1"
            _write_depth_dir(spec_dir, z_plate, noise_sigma=0.02, seed=4)

            box = detect_specimen_box(spec_dir, baseline)
            self.assertGreater(box[0], 0.25)
            self.assertGreater(box[1], 0.25)
            self.assertLess(box[2], 0.75)
            self.assertLess(box[3], 0.75)
            self.assertLess(box[0], 0.36)
            self.assertGreater(box[2], 0.64)

            # 无高出台面的空白样本应给出清晰提示
            empty_dir = root / "spec_empty_V1"
            _write_depth_dir(empty_dir, np.full((h, w), 450.0, dtype=np.float32), noise_sigma=0.02, seed=5)
            with self.assertRaises(ValueError):
                detect_specimen_box(empty_dir, baseline)

            # 在 FlatnessDemos 上串联 auto_box_specimen 与清空厚度重算
            demos = FlatnessDemos(root)

            class _Cam:
                def capture_plate(self, serial, dst, cid, progress=None):
                    target = dst / "raw" / cid
                    src = base_dir if "baseline" in cid else spec_dir
                    target.parent.mkdir(parents=True, exist_ok=True)
                    import shutil
                    shutil.copytree(src, target)
                    return target

            cam = _Cam()
            demos.capture_baseline(cam, {"V1": "SN_V1"}, "V1", [0.15, 0.15, 0.85, 0.85], lambda _: None)
            cur = demos.capture_specimen(cam, {"V1": "SN_V1"}, "V1", "测试方板", 1.0, 6.0, lambda _: None)
            sid = cur["id"]
            iid = cur["specimens"][0]["id"]

            updated = demos.auto_box_specimen(sid, iid, tolerance_mm=0.5, nominal_thickness_mm=None)
            it = updated["specimens"][0]
            self.assertEqual(it["tolerance_mm"], 0.5)
            self.assertIsNone(it["nominal_thickness_mm"])
            self.assertIsNone(it["views"]["primary"]["thickness_err_mm"])
            self.assertGreater(it["box"][0], 0.25)
            self.assertLess(it["box"][2], 0.75)
            self.assertTrue(demos.artifact(sid, "chart_2d", iid).read_bytes().startswith(b"\x89PNG"))
            self.assertTrue(demos.artifact(sid, "chart_3d", iid).read_bytes().startswith(b"\x89PNG"))


if __name__ == "__main__":
    unittest.main()
