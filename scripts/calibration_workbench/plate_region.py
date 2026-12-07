"""Register a shared area of the printed A3 board in both RGB previews."""

import json
from typing import NamedTuple

import cv2
import numpy as np

from calibrate_intrinsics import _load_transform_d2c
from .depth_preview import representative_depth
from .geometry import color_roi_points
from .plate_tags import _tag_center, color_view, tag_detector, tag_view


# Millimetres from the upper left of the printed back. The 54 mm tags
# seed the perspective transform. L marks and optional 16 mm squares refine it.
_TAG_OFFSETS = np.array([[-27, -27], [27, -27], [27, 27], [-27, 27]], dtype=float)
_TAGS = np.vstack([_TAG_OFFSETS + [x, 122] for x in (166, 254)])
_CORNERS = np.array([[85, 152], [335, 152], [335, 272], [85, 272]], dtype=float)
# Include both codes and extend down towards the printed measurement area.
_ALIGNMENT_AREA = np.array([[85, 85], [335, 85], [335, 262], [85, 262]], dtype=float)
_DIRECTIONS = ((1, 1), (-1, 1), (-1, -1), (1, -1))
_BLOCK_OFFSET_MM = 36
_BLOCK_HALF_MM = 8
_BLOCK_TEMPLATE_HALF_MM = 12
_PX_PER_MM = 2
_TEMPLATE_START = -5
_TEMPLATE_END = 27
_SEARCH = 10 * _PX_PER_MM
_RECTIFY = np.diag([_PX_PER_MM, _PX_PER_MM, 1.0])
_ARM_EXTENT = np.array([[-3, -3], [24, -3], [24, 2], [2, 24], [-3, 24]])
_BLOCK_EXTENT = np.array([[-10, -10], [10, -10], [10, 10], [-10, 10]])
DISC_ROI_DIAMETER_MM = 72.0
DISC_ROI_VERTICES = 16


class BoardView(NamedTuple):
    homography: np.ndarray
    matrix: np.ndarray
    distortion: np.ndarray
    size: np.ndarray
    visible_corners: int
    landmarks: list
    board_points: np.ndarray
    image_points: np.ndarray


def _map(points, transform):
    return cv2.perspectiveTransform(np.asarray(points, dtype=np.float64).reshape(-1, 1, 2), transform).reshape(-1, 2)


def _undistort(points, matrix, distortion):
    return cv2.undistortPoints(np.asarray(points, dtype=np.float64).reshape(-1, 1, 2),
                               matrix, distortion, P=matrix).reshape(-1, 2)


def _project(points, transform, matrix, distortion):
    pixels = _map(points, transform)
    rays = np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(matrix).T
    return cv2.projectPoints(rays, np.zeros(3), np.zeros(3), matrix, distortion)[0].reshape(-1, 2)


def _corner_template():
    coords = np.arange(_TEMPLATE_START * _PX_PER_MM, _TEMPLATE_END * _PX_PER_MM + 1) / _PX_PER_MM
    x, y = np.meshgrid(coords, coords)
    arms = ((-1.8 <= x) & (x <= 0) & (-1.8 <= y) & (y <= 22.1)) | (
        (-1.8 <= y) & (y <= 0) & (-1.8 <= x) & (x <= 22.1))
    return np.where(arms, 0, 255).astype(np.uint8)


_TEMPLATE = _corner_template()
_BLOCK_COORDS = np.arange(-_BLOCK_TEMPLATE_HALF_MM * _PX_PER_MM,
                          _BLOCK_TEMPLATE_HALF_MM * _PX_PER_MM + 1) / _PX_PER_MM
_BLOCK_INSIDE = (-_BLOCK_HALF_MM <= _BLOCK_COORDS) & (_BLOCK_COORDS < _BLOCK_HALF_MM)
_BLOCK_TEMPLATE = np.where(np.outer(_BLOCK_INSIDE, _BLOCK_INSIDE), 0, 255).astype(np.uint8)


def _locate_mark(rectified, center, template, start, min_score, min_contrast):
    x, y = np.rint((center + start) * _PX_PER_MM).astype(int)
    height, width = template.shape
    search = rectified[y-_SEARCH:y+height+_SEARCH, x-_SEARCH:x+width+_SEARCH]
    score = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (u, v) = cv2.minMaxLoc(score)
    match = search[v:v+height, u:u+width]
    mask = template == 0
    contrast = float(match[~mask].mean() - match[mask].mean())
    if peak < min_score or contrast < min_contrast:
        return None
    return center + (np.array([u, v]) - _SEARCH) / _PX_PER_MM


def _locate_corner(rectified, corner, signs):
    sx, sy = signs
    template = _TEMPLATE[::sy, ::sx].copy()
    start = np.minimum(_TEMPLATE_START * np.array(signs), _TEMPLATE_END * np.array(signs))
    return _locate_mark(rectified, corner, template, start, .46, 25)


def _clip(left, right):
    area, points = cv2.intersectConvexConvex(left.astype(np.float32), right.astype(np.float32))
    if points is None or area <= 0:
        return None
    return _hull(points)


def _hull(points):
    return cv2.convexHull(points.astype(np.float32)).reshape(-1, 2).astype(float)


def _register_view(image, factory, detector):
    gray, quads, matrix, distortion = tag_view(image, factory, [0, 0, 1, 1], detector)
    size = np.asarray(gray.shape[::-1])
    observed = _undistort(np.vstack(quads), matrix, distortion)
    homography, _ = cv2.findHomography(_TAGS, observed)
    if homography is None or np.max(np.linalg.norm(_map(_TAGS, homography)-observed, axis=1)) > 1.7:
        raise ValueError("定位码与版式不匹配。请用背面印有 54 mm A、B 码和粗角标的通用板。")

    rectified = cv2.warpPerspective(cv2.undistort(gray, matrix, distortion),
                                    _RECTIFY @ np.linalg.inv(homography), (840, 594),
                                    borderValue=255)
    physical, found = [], []

    def fully_visible(outline):
        pixels = _project(outline, homography, matrix, distortion)
        return bool(np.all((pixels >= 3) & (pixels <= size - 4)))

    for corner, signs, name in zip(_CORNERS, _DIRECTIONS, ("左上", "右上", "右下", "左下")):
        visible_corner = fully_visible(corner + _ARM_EXTENT * signs)
        mark = corner
        detected = _locate_corner(rectified, corner, signs) if visible_corner else None
        if detected is None:
            block = corner + [-_BLOCK_OFFSET_MM * signs[0], 0]
            if fully_visible(block + _BLOCK_EXTENT):
                detected = _locate_mark(rectified, block, _BLOCK_TEMPLATE, -_BLOCK_TEMPLATE_HALF_MM, .70, 35)
                mark = block
        if detected is None:
            if visible_corner:
                raise ValueError(f"未确认板上{name}粗角标或辅助定位块。请移开遮挡、检查反光，或手动框选。")
            continue
        physical.append(mark)
        found.append(_map([detected], homography)[0])
    if not found:
        raise ValueError("至少需要一个完整粗角标或辅助定位块入镜。请调整板的位置，或手动框选。")
    board_points = np.vstack((_TAGS, physical))
    image_points = np.vstack((observed, found))
    homography, _ = cv2.findHomography(board_points, image_points)
    if homography is None:
        raise ValueError("无法确定测量区四角，请调整板的位置。")

    landmarks = [(_tag_center(quad, matrix, distortion) / size).tolist() for quad in quads]
    return BoardView(homography, matrix, distortion, size, len(found), landmarks, board_points, image_points)


def _visible_region(view, outline):
    H, K, distortion, size = view[:4]
    visible = np.array([[3, 3], [size[0]-4, 3], size-4, [3, size[1]-4]])
    clipped = _clip(_project(outline, H, K, distortion), visible)
    if clipped is None:
        raise ValueError("测量区没有入镜，请调整板的位置。")
    return _map(_undistort(clipped, K, distortion), np.linalg.inv(H))


def _registered_views(images, factories):
    detector = tag_detector()
    views = []
    for index, (image, factory) in enumerate(zip(images, factories), start=1):
        try:
            views.append(_register_view(image, factory, detector))
        except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
            raise ValueError(f"V{index}：{exc}") from exc
    return views


def detect_plate_region(images, factories, *, for_alignment=False):
    outline = _ALIGNMENT_AREA if for_alignment else _CORNERS
    views = _registered_views(images, factories)
    if not views:
        raise ValueError("缺少可用于识别通用板的相机画面。")
    common = outline
    for view in views:
        common = _clip(common, _visible_region(view, outline))
        if common is None:
            break
    if common is None or np.min(np.ptp(common, axis=0)) < 30:
        raise ValueError("可见测量区太小，请调整板的位置或手动框选。")
    if for_alignment:
        contour = common.astype(np.float32)
        if any(cv2.pointPolygonTest(contour, tuple(point), True) < 3 for point in _TAGS):
            raise ValueError("两路选区需完整包含 A、B 码并保留白边。请把板移到两路画面的共同视野中央。")
    rois = [_project(common, view.homography, view.matrix, view.distortion) / view.size for view in views]
    if any(not np.isfinite(roi).all() or np.any((roi < 0) | (roi > 1)) for roi in rois):
        raise ValueError("测量区太靠近画面边缘，请调整板的位置或手动框选。")
    result = {"rois": [_hull(roi).tolist() for roi in rois], "visible_corners": [view.visible_corners for view in views]}
    if for_alignment:
        result["landmarks"] = [view.landmarks for view in views]
    return result


def _checkerboard_region(image, factory, board):
    pattern, points, criteria = board
    gray, matrix, distortion = color_view(image, factory)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    found, corners = cv2.findChessboardCorners(gray, pattern, flags)
    if found:
        corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)
    else:
        found, corners = cv2.findChessboardCornersSB(gray, pattern)
    if not found:
        raise ValueError(f"未找到完整的 {pattern[0]} × {pattern[1]} 棋盘内角点。")

    board_points = points[:, :2]
    observed = _undistort(corners, matrix, distortion)
    homography, _ = cv2.findHomography(board_points, observed)
    if homography is None or np.max(np.linalg.norm(_map(board_points, homography) - observed, axis=1)) > 3:
        raise ValueError("棋盘角点和板面不一致，请检查反光或翘曲。")

    # A centred rectangle maps to the same patch even when one view orders
    # the unmarked checkerboard corners in the opposite direction.
    inset = float(board_points[1, 0]) * .25
    left, top = board_points.min(axis=0) + inset
    right, bottom = board_points.max(axis=0) - inset
    outline = [[left, top], [right, top], [right, bottom], [left, bottom]]
    size = np.asarray(gray.shape[::-1])
    projected = _project(outline, homography, matrix, distortion)
    if not np.isfinite(projected).all() or np.any((projected < 3) | (projected > size - 4)):
        raise ValueError("棋盘中央测量区太靠近画面边缘。")
    return _hull(projected / size).tolist()


def detect_scale_region(images, factories, board, *, face=None):
    if face in (None, "front"):
        rois = []
        for index, (image, factory) in enumerate(zip(images, factories), start=1):
            try:
                rois.append(_checkerboard_region(image, factory, board))
            except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
                if face == "front":
                    raise ValueError(f"V{index} 棋盘面：{exc}") from exc
                front_issue = f"V{index} 棋盘面：{exc}"
                break
        else:
            return {"face": "front", "rois": rois}
    try:
        return {"face": "back", "rois": detect_plate_region(images, factories)["rois"]}
    except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
        if face == "back":
            raise ValueError(f"定位码面：{exc}") from exc
        raise ValueError(f"{front_issue} 定位码面：{exc}") from exc


def plate_box_in_depth(raw_dir, color_roi, factory):
    """Project the detected plate patch into depth and inscribe a sampling rectangle."""
    depth, _ = representative_depth(raw_dir / "depth_stack.npy")
    intr = json.loads((raw_dir / "meta.json").read_text(encoding="utf-8"))["intrinsics"]
    _, (rows, columns) = color_roi_points(depth, intr, color_roi, factory)
    if len(rows) < 100:
        raise ValueError("已识别平板，但该区域的有效深度点不足。")
    polygon = cv2.convexHull(np.column_stack((columns, rows)).astype(np.float32))
    _, _, width, height = cv2.boundingRect(polygon)
    moments = cv2.moments(polygon)
    if not moments["m00"]:
        raise ValueError("平板在深度图上的采样区过窄。")
    center = np.array([moments["m10"], moments["m01"]]) / moments["m00"]
    directions = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    size = np.array([width, height])
    for fraction in np.linspace(.45, .10, 15):
        corners = center + directions * size * fraction
        if all(cv2.pointPolygonTest(polygon, tuple(point), True) >= 3 for point in corners):
            low, high = corners.min(axis=0), corners.max(axis=0)
            return (np.r_[low, high] / np.tile(depth.shape[::-1], 2)).tolist()
    raise ValueError("平板在深度图上的采样区过窄。")


def disc_thickness(value):
    if type(value) not in (int, float) or not 1 <= value <= 15:
        raise ValueError("请输入圆盘底座的实测厚度，范围为 1–15 mm。")
    return float(value)


def disc_center_in_image(roi):
    """Intersect the projected diameter lines of the saved circular selection."""
    polygon = np.asarray(roi, dtype=float)
    if polygon.shape == (DISC_ROI_VERTICES, 2):
        rays = np.c_[polygon, np.ones(DISC_ROI_VERTICES)]
        half = DISC_ROI_VERTICES // 2
        quarter = half // 2
        center = np.cross(np.cross(rays[0], rays[half]), np.cross(rays[quarter], rays[half + quarter]))
        if abs(center[2]) > 1e-12:
            return (center[:2] / center[2]).tolist()
    return polygon.mean(axis=0).tolist()


def _board_pose(view):
    objects = np.column_stack((view.board_points, np.zeros(len(view.board_points))))
    found, rotation, translation = cv2.solvePnP(
        objects, view.image_points, view.matrix, None, flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not found or not np.isfinite(translation).all() or translation[2, 0] <= 0:
        raise ValueError("无法计算通用板的空间姿态。")
    matrix = cv2.Rodrigues(rotation)[0]
    facing = -1 if matrix[:, 2] @ translation[:, 0] > 0 else 1
    return rotation, translation, matrix, facing


def detect_disc_region(images, factories, thickness_mm):
    """Project one physical circle inside the top of the centered Ø80 mm disc."""
    thickness_mm = disc_thickness(thickness_mm)
    center = _CORNERS.mean(axis=0)
    angles = np.arange(DISC_ROI_VERTICES) * (2 * np.pi / DISC_ROI_VERTICES)
    circle = center + DISC_ROI_DIAMETER_MM/2 * np.column_stack((np.cos(angles), np.sin(angles)))
    views = _registered_views(images, factories)
    rois = []
    for index, view in enumerate(views, start=1):
        try:
            rotation, translation, _, facing = _board_pose(view)
            points = np.column_stack((circle, np.full(len(circle), facing * thickness_mm)))
            projected = cv2.projectPoints(points, rotation, translation, view.matrix, view.distortion)[0].reshape(-1, 2)
            if not np.isfinite(projected).all() or not np.all((projected >= 3) & (projected <= view.size - 4)):
                raise ValueError("圆盘顶面需完整进入视野。")
            rois.append(_hull(projected / view.size).tolist())
        except (ValueError, cv2.error) as exc:
            raise ValueError(f"V{index}：{exc}") from exc
    return {"rois": rois, "visible_corners": [view.visible_corners for view in views]}


def centered_cylinder_axis(image, factory, radius_mm, length_mm, top_mm):
    """Convert the long-edge-aligned fixture on the board to the V1 depth frame."""
    try:
        view = _registered_views([image], [factory])[0]
        rvec, translation, rotation, facing = _board_pose(view)
        x, y = _CORNERS.mean(axis=0)
        positions = np.array([[x - length_mm / 2, y], [x + length_mm / 2, y]])
        centers = np.column_stack((positions, np.full(2, facing * (top_mm - radius_mm))))
        top = np.column_stack((positions, np.full(2, facing * top_mm)))
        color_from_depth = _load_transform_d2c(factory)
        if color_from_depth is None or not np.isfinite(color_from_depth).all():
            raise ValueError("V1 缺少有效的机内深度到彩色变换。")
        axis_color = centers @ rotation.T + translation[:, 0]
        axis_depth = np.linalg.solve(color_from_depth[:3, :3],
                                     (axis_color - color_from_depth[:3, 3]).T).T
        pixels, _ = cv2.projectPoints(top, rvec, translation, view.matrix, view.distortion)
        crown_guide = pixels.reshape(2, 2) / view.size
        if not np.isfinite(crown_guide).all() or np.any((crown_guide <= 0) | (crown_guide >= 1)):
            raise ValueError("圆管两端的定位线需要都在 V1 画面里。请调整通用板的位置。")
        return {"axis_endpoints_mm": axis_depth.tolist(), "guide_v1": crown_guide.tolist()}
    except (cv2.error, np.linalg.LinAlgError) as exc:
        raise ValueError("无法由通用板定位圆管轴线。请让 V1 看清背面的定位码和角标。") from exc
