"""Verify AprilTag identity, center projection and capture provenance."""

from contextlib import closing
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import pypdfium2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from calibration_workbench.plate_tags import (  # noqa: E402
    TAG_FAMILY, TAG_IDS, _tag_center, detect_plate_tags, plate_tags_available,
)
from calibration_workbench.server import WEB  # noqa: E402
from calibration_workbench.session import CalibrationSession, ROLES  # noqa: E402


WIDTH, HEIGHT = 1280, 720
K = np.array([[970., 0, 640.], [0, 970., 360.], [0, 0, 1.]])
DISTORTION = np.array([.21, -.08, .002, -.001, .03])
BOXES = [[.2, .2, .8, .8], [.2, .2, .8, .8]]


def render_view(rotation):
    image = np.full((HEIGHT, WIDTH), 255, np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    square = np.array([[-18., -18., 0.], [18., -18., 0.], [18., 18., 0.], [-18., 18., 0.]])
    source = np.array([[0, 0], [159, 0], [159, 159], [0, 159]], np.float32)
    shift = np.array([21., 10., 390.])
    centers = []
    for tag, x in zip(TAG_IDS, (-41., 41.)):
        points = square + [x, 0, 0]
        projected, _ = cv2.projectPoints(points, rotation, shift, K, DISTORTION)
        corners = projected.reshape(4, 2).astype(np.float32)
        homography = cv2.getPerspectiveTransform(source, corners)
        marker = cv2.aruco.generateImageMarker(dictionary, tag, 160)
        warped = cv2.warpPerspective(marker, homography, (WIDTH, HEIGHT), borderValue=255)
        image = np.minimum(image, warped)
        center, _ = cv2.projectPoints(np.array([[x, 0., 0.]]), rotation, shift, K, DISTORTION)
        centers.append(center.reshape(2))
    return cv2.imencode(".jpg", image)[1].tobytes(), np.asarray(centers)


@unittest.skipUnless(plate_tags_available(), "OpenCV AprilTag detector unavailable")
class TestPlateTags(unittest.TestCase):
    def test_tag_center_removes_lens_distortion_before_diagonal_intersection(self):
        points = np.array([[-20., -20., 0.], [20., -20., 0.], [20., 20., 0.], [-20., 20., 0.]])
        rotation = np.array([.7, -.45, .9])
        shift = np.array([120., 50., 310.])
        corners, _ = cv2.projectPoints(points, rotation, shift, K, DISTORTION)
        goal, _ = cv2.projectPoints(np.zeros((1, 3)), rotation, shift, K, DISTORTION)
        np.testing.assert_allclose(_tag_center(corners, K, DISTORTION), goal.reshape(2), atol=1e-4)

    def test_printable_a4_contains_the_same_two_coded_ids(self):
        with pypdfium2.PdfDocument(str(WEB / "plate-tags.pdf")) as pdf:
            self.assertEqual(len(pdf), 1)
            with closing(pdf[0]) as page:
                np.testing.assert_allclose(page.get_size(), (595.276, 841.89), atol=.1)
                with closing(page.render(scale=1.1)) as preview:
                    gray = np.asarray(preview.to_pil().convert("L"))
                    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
                    _, ids, _ = cv2.aruco.ArucoDetector(dictionary).detectMarkers(gray)
                    self.assertEqual(sorted(ids.ravel()), sorted(TAG_IDS))

    def test_session_matches_reversed_views_and_redetects_for_capture(self):
        left, left_centers = render_view(np.array([.34, -.40, .26]))
        right, right_centers = render_view(np.array([-.22, .19, 2.95]))
        self.assertLess(left_centers[0, 0], left_centers[1, 0])
        self.assertGreater(right_centers[0, 0], right_centers[1, 0])
        with TemporaryDirectory() as scratch:
            session = CalibrationSession(Path(scratch))
            session.serials = ["left", "right"]
            session.session = {"version": "test", "serials": session.serials.copy()}
            session.preview_on = True
            session.stereo = {"test": True}
            session.scale = {"result": {"pass": True}}
            raw, _ = session._paths("test")
            for role in ROLES:
                file = raw / role / "intrinsics_factory.json"
                file.parent.mkdir(parents=True)
                file.write_text(json.dumps({"rgb_intrinsic": {"fx": K[0, 0], "fy": K[1, 1],
                    "cx": K[0, 2], "cy": K[1, 2], "width": WIDTH, "height": HEIGHT,
                    "dist_coeffs": DISTORTION.tolist()}}), encoding="utf-8")
            session._on_frame(0, left, time.monotonic(), 0)
            session._on_frame(1, right, time.monotonic(), 0)
            selection = {"rois": BOXES, "version": "test"}
            actual = session.find_plate_landmarks(selection)["landmarks"]
            np.testing.assert_allclose(np.asarray(actual) * [WIDTH, HEIGHT], [left_centers, right_centers], atol=1)
            with self.assertRaisesRegex(ValueError, "V1.*没有找到完整"):
                detect_plate_tags([left, right], [raw / role / "intrinsics_factory.json" for role in ROLES],
                                  [[.2, .2, .48, .8], BOXES[1]])
            new_right, new_centers = render_view(np.array([-.12, .07, 2.80]))
            session._on_frame(1, new_right, time.monotonic(), 0)
            with (patch.object(session, "_start_job", side_effect=lambda _, job: job()),
                  patch.object(session, "_measure_plate") as capture):
                session.measure_plate({**selection, "landmark_source": TAG_FAMILY, "landmarks": []})
                args = capture.call_args.args
                self.assertNotEqual(args[3][1], actual[1])
                np.testing.assert_allclose(np.asarray(args[3]) * [WIDTH, HEIGHT], [left_centers, new_centers], atol=1)
                self.assertEqual(args[-1], TAG_FAMILY)


if __name__ == "__main__":
    unittest.main()
