"""Check the near-180-degree solve and independent depth acceptance gates."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from calibrate_intrinsics import _fit_transform  # noqa: E402
from calibration_workbench.geometry import compare_scale_planes, plate_result, scale_offset_diagnostic, write_json  # noqa: E402
from calibration_workbench.session import CalibrationSession  # noqa: E402


def patch(x0, nx, ny):
    x, y = np.meshgrid(x0 + np.arange(nx)*3., np.arange(ny)*3.)
    return np.c_[x.ravel(), y.ravel(), np.full(x.size, 450.)]


def plane(z, offset=0, tilt=0):
    a = np.deg2rad(tilt)
    return {"center_mm": [offset, 0, z], "normal": [np.sin(a),0,np.cos(a)]}


class TestCalibrationQuality(unittest.TestCase):
    def test_rotate_across_pi_on_general_axis(self):
        axis = np.array([2., 1., -3.])
        axis /= np.linalg.norm(axis)
        matrices = [cv2.Rodrigues(axis*np.deg2rad(a))[0] for a in (179.8,-179.8)]
        fit = _fit_transform([(matrix, [2,3,4]) for matrix in matrices])
        self.assertAlmostEqual(np.linalg.det(fit[:3,:3]),1.)
        expected = cv2.Rodrigues(axis*np.pi)[0]
        np.testing.assert_allclose(fit[:3,:3],expected,atol=1e-7)
        np.testing.assert_equal(fit[:3,3],[2,3,4])

    def test_depth_scale_checks_both_views_and_parallelism(self):
        first = [plane(400), plane(401)]
        near = [plane(500,50), plane(501.2,30)]
        self.assertTrue(compare_scale_planes(first,near,100)["pass"])
        far = [plane(500), plane(501.6)]
        report = compare_scale_planes(first,far,100)
        self.assertFalse(report["pass"])
        self.assertAlmostEqual(report["views"][1]["relative_error_pct"],.6)
        self.assertFalse(compare_scale_planes(first,[plane(500,0,2),plane(501)],100)["pass"])

    def test_scale_diagnostic_suggests_interval_without_changing_acceptance(self):
        first = [plane(400), plane(400)]
        second = [plane(501.6), plane(502)]
        report = compare_scale_planes(first, second, 100)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "depth_scale_web.json"
            write_json(path, {"result": report})
            original = path.read_bytes()
            state = CalibrationSession._scale_summary(path.parent)
            self.assertFalse(state["result"]["pass"])
            self.assertEqual(state["result"]["nominal_mm"], 100)
            self.assertEqual(path.read_bytes(), original)
        diagnosis = state["offset_diagnostic"]
        self.assertEqual(diagnosis["status"], "match")
        self.assertEqual(diagnosis["window_mm"], [95, 105])
        low, high = diagnosis["candidate_mm"]
        self.assertAlmostEqual(low, 102 / 1.005)
        self.assertAlmostEqual(high, 101.6 / .995)
        self.assertTrue(compare_scale_planes(first, second, (low + high) / 2)["pass"])
        self.assertIsNone(scale_offset_diagnostic(compare_scale_planes(first, second, 102)))

    def test_scale_diagnostic_respects_supported_range_and_parallelism(self):
        first = [plane(400), plane(400)]
        clipped = scale_offset_diagnostic(compare_scale_planes(first, [plane(455.2), plane(455.2)], 50))
        self.assertEqual(clipped["window_mm"], [50, 55])
        self.assertEqual(clipped["candidate_mm"][1], 55)
        mismatched = scale_offset_diagnostic(compare_scale_planes(first, [plane(500), plane(503)], 100))
        self.assertEqual(mismatched["status"], "no_match")
        tilted = scale_offset_diagnostic(compare_scale_planes(first, [plane(502, tilt=2), plane(502)], 100))
        self.assertEqual(tilted["status"], "parallelism")

    def test_low_overlap_and_low_residual_are_not_enough(self):
        common = patch(0,20,20)
        left = np.vstack([common,patch(-260,60,45)])
        right = np.vstack([common,patch(100,60,45)])
        report = plate_result(left,right,np.eye(4))
        self.assertEqual(report["p95_mm"],0)
        self.assertAlmostEqual(report["overlap_ratios"][0],.129032258)
        self.assertFalse(report["pass"])
        self.assertTrue(plate_result(left,left,np.eye(4))["pass"])
