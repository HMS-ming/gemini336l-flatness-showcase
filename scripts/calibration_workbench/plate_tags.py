"""Find the two coded landmarks on the printable alignment target."""

import json

import cv2
import numpy as np

from calibrate_intrinsics import _load_intrinsics
from .alignment import landmark_selections
from .geometry import read_json


TAG_IDS = {17: "A", 42: "B"}
TAG_FAMILY = "apriltag_36h11"
MIN_TAG_SIDE_PX = 18


def plate_tags_available():
    aruco = getattr(cv2, "aruco", None)
    return all(hasattr(aruco, name) for name in ("ArucoDetector", "DetectorParameters", "DICT_APRILTAG_36h11"))


def _tag_center(corners, camera_matrix, distortion):
    # Perspective preserves the intersection of the diagonals after lens distortion is removed.
    rays = cv2.undistortPoints(corners.reshape(-1, 1, 2), camera_matrix, distortion).reshape(4, 2)
    a, b, c, d = np.column_stack((rays, np.ones(4)))
    center = np.cross(np.cross(a, c), np.cross(b, d))
    if abs(center[2]) < 1e-9:
        raise ValueError("定位码在画面中接近一条线，请让相机看清四角。")
    center /= center[2]
    pixels, _ = cv2.projectPoints(center.reshape(1, 3), np.zeros(3), np.zeros(3), camera_matrix, distortion)
    return pixels.reshape(2)


def tag_detector():
    if not plate_tags_available():
        raise ValueError("当前 OpenCV 无法自动找码。请使用手动框选。")
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    return cv2.aruco.ArucoDetector(dictionary, params)


def color_view(image, factory):
    gray = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("彩色画面无法读取，请等画面刷新后再试。")
    height, width = gray.shape
    rgb = json.loads(read_json(factory))["rgb_intrinsic"]
    if rgb["width"] * height != rgb["height"] * width:
        raise ValueError("预览和标定图像的宽高比不一致。")
    size = np.array([width, height], dtype=float)
    factory_size = np.array([rgb["width"], rgb["height"]], dtype=float)
    matrix, distortion = _load_intrinsics(factory)
    matrix[:2] *= size[0] / factory_size[0]
    return gray, matrix, distortion


def tag_view(image, factory, roi, detector):
    gray, matrix, distortion = color_view(image, factory)
    size = np.array(gray.shape[::-1], dtype=float)
    polygons, ids, _ = detector.detectMarkers(gray)
    found = {}
    for tag, quad in zip(ids.ravel() if ids is not None else (), polygons):
        if tag not in TAG_IDS:
            continue
        points = quad.reshape(4, 2).astype(float)
        normalized = points / size
        if (np.any(normalized <= roi[:2]) or np.any(normalized >= roi[2:]) or
                np.min(np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)) < MIN_TAG_SIDE_PX):
            continue
        if tag in found:
            raise ValueError(f"识别到两个 {TAG_IDS[tag]} 码，请每个字母只贴一张。")
        found[tag] = points
    missing = [name for tag, name in TAG_IDS.items() if tag not in found]
    if missing:
        raise ValueError(f"没有找到完整的 {'、'.join(missing)} 码。请把两枚码完整框入、保留白边，并检查是否反光或太小。")
    return gray, [found[tag] for tag in TAG_IDS], matrix, distortion


def detect_plate_tags(images, factories, rois):
    detector = tag_detector()
    result = []
    for index, (image, factory, roi) in enumerate(zip(images, factories, rois), start=1):
        try:
            gray, corners, matrix, distortion = tag_view(image, factory, roi, detector)
            size = np.asarray(gray.shape[::-1])
            result.append([(_tag_center(quad, matrix, distortion) / size).tolist() for quad in corners])
        except (ValueError, cv2.error) as exc:
            raise ValueError(f"V{index}：{exc}") from exc
    return landmark_selections(result, rois)
