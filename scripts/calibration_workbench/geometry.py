"""Geometry and independent depth checks for the local calibration workbench."""

import json
from math import isfinite
import warnings
from pathlib import Path

import cv2
import numpy as np

from calibrate_intrinsics import _load_depth_frame, _load_intrinsics, _load_transform_d2c
from sfa.fusion import overlap_alignment_error

MIN_TILT_DEG = 10
MIN_SEPARATION_DEG = 7
HOLDOUT_COUNT = 3
DEPTH_LIMIT_MM = 2.0
ALIGNMENT_VOXEL_MM = 3.0
REFINED_ALIGNMENT_VOXEL_MM = 2.0
PLATE_MIN_OVERLAP_RATIO = 0.5
SCALE_LIMIT_PCT = 0.5
SCALE_ANGLE_LIMIT_DEG = 1.0
SCALE_MIN_OFFSET_MM = 50
SCALE_MAX_OFFSET_MM = 500
SCALE_DIAGNOSTIC_RADIUS_MM = 5
POSE_HINTS = (
    ("平放棋盘", "把棋盘平放在共同视野中央，作为后面倾角的参考。"),
    ("抬起一条长边", "固定对侧边，抬高靠你的一条长边。"),
    ("换对面的长边", "先放平，再抬起刚才固定的那条长边。"),
    ("抬起一条短边", "改抬短边，让棋盘朝另一个方向倾斜。"),
    ("换对面的短边", "先放平，再抬起对面的短边。"),
    ("抬起一个角", "抬起一个角，再把整张棋盘移向共同视野稍空的一侧。"),
    ("换对角", "改抬对角，保持整张棋盘都在两路画面中。"),
    ("留出验证 · 换一个倾斜方向", "选择一个前面没拍过的斜向，棋盘放稳后拍摄。"),
    ("留出验证 · 换位置和倾斜方向", "把棋盘稍微移远或移近，再朝新的方向倾斜。"),
    ("留出验证 · 换最后一个斜向", "调整抬高的位置，直到与前面各组角度都有区别。"),
)


def read_json(path):
    return Path(path).read_text(encoding="utf-8-sig")


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def normal_for_corners(corners, object_points, camera):
    K, distortion = camera
    ok, rot, _ = cv2.solvePnP(object_points, corners, K, distortion, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError("无法由棋盘角点求出姿态。")
    return cv2.Rodrigues(rot)[0][:, 2]


def normal_angle(a, b):
    return float(np.degrees(np.arccos(np.clip(abs(np.dot(a, b)), 0, 1))))


def check_pose(normal, captures):
    if not captures:
        return {"tilt_deg": None, "separation_deg": None, "issue": None}
    tilt = normal_angle(normal, captures[0]["normal"])
    separation = min(normal_angle(normal, item["normal"]) for item in captures)
    issue = None
    if tilt < MIN_TILT_DEG:
        issue = f"当前倾斜 {tilt:.1f}°，继续抬高，达到 {MIN_TILT_DEG}° 后再拍。"
    elif separation < MIN_SEPARATION_DEG:
        issue = f"与最接近的一组只差 {separation:.1f}°，请换一个方向，拉开到 {MIN_SEPARATION_DEG}°。"
    return {"tilt_deg": tilt, "separation_deg": separation, "issue": issue}


def read_fit_matrix(stereo, left, right):
    color = np.asarray(stereo["T_cam1_cam2_fit"]).reshape(4, 4)
    left_d2c = _load_transform_d2c(left)
    right_d2c = _load_transform_d2c(right)
    for transform in (left_d2c, right_d2c):
        if transform is None or not np.all(np.isfinite(transform)):
            raise ValueError("缺少机内深度到彩色的变换。")
        rot = transform[:3, :3]
        if not np.allclose(rot.T @ rot, np.eye(3), atol=1e-3) or np.linalg.det(rot) < 0.99:
            raise ValueError("机内深度到彩色的旋转无效。")
    return np.linalg.inv(left_d2c) @ color @ right_d2c


def plate_cloud(depth_path, selection, factory):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        z, depth = _load_depth_frame(depth_path)
    xyz, _ = color_roi_points(z, depth, selection, factory)
    if len(xyz) < 1500:
        raise ValueError(f"{depth_path.name} 的框内只有 {len(xyz)} 个有效深度点。请框大一些，四边仍需在平板内。")
    return xyz


def roi_vertices(selection):
    if np.ndim(selection) == 1:
        x0, y0, x1, y1 = selection
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)
    return np.asarray(selection, dtype=float)


def color_roi_points(z, depth, selection, factory):
    """Return native depth points and their source image indices in a normalized color ROI."""
    K, distortion = _load_intrinsics(factory)
    parameters = json.loads(read_json(factory))
    rgb = parameters["rgb_intrinsic"]
    d2c = _load_transform_d2c(factory)
    if d2c is None:
        raise ValueError("缺少深度到彩色相机的变换。")
    y, x = np.nonzero((z >= 200.0) & (z <= 1500.0))
    values = z[y, x]
    xyz = np.column_stack(((x-depth["cx"])*values/depth["fx"], (y-depth["cy"])*values/depth["fy"], values))
    if len(xyz) == 0:
        return xyz, (y, x)
    rotation = cv2.Rodrigues(d2c[:3, :3])[0]
    uv = cv2.projectPoints(xyz, rotation, d2c[:3, 3], K, distortion)[0].reshape(-1, 2)
    polygon = roi_vertices(selection) * [rgb["width"], rgb["height"]]
    x0, y0 = polygon.min(axis=0)
    x1, y1 = polygon.max(axis=0)
    use = (uv[:, 0] >= x0) & (uv[:, 0] <= x1) & (uv[:, 1] >= y0) & (uv[:, 1] <= y1)
    if np.ndim(selection) == 2:
        indices = np.flatnonzero(use)
        points = uv[indices]
        contour = cv2.convexHull(polygon.astype(np.float32)).reshape(-1, 2)
        for a, b in zip(contour, np.roll(contour, -1, axis=0)):
            dx, dy = b - a
            use[indices] &= dx * (points[:, 1] - a[1]) - dy * (points[:, 0] - a[0]) >= 0
    return xyz[use], (y[use], x[use])


def fit_plane(points):
    sample = points
    for _ in range(4):
        center = sample.mean(axis=0)
        _, axes = np.linalg.eigh(np.cov((sample-center).T))
        normal = axes[:, 0]
        offsets = (points-center) @ normal
        mid = np.median(offsets)
        abs_error = np.abs(offsets-mid)
        keep = abs_error <= max(1.5, 3 * 1.4826*np.median(abs_error))
        sample = points[keep]
    return center + mid*normal, normal, float(np.percentile(abs_error, 95))


def plate_result(left, right, transform, *, voxel_mm=ALIGNMENT_VOXEL_MM):
    right = right @ transform[:3, :3].T + transform[:3, 3]
    forward = overlap_alignment_error(left, right, voxel_mm=voxel_mm, max_dist_mm=15)
    backward = overlap_alignment_error(right, left, voxel_mm=voxel_mm, max_dist_mm=15)
    comparisons = (forward, backward)
    ratios = [float(result.get("overlap_ratio_a", 0.0)) for result in comparisons]
    residuals = [result.get("p95_mm") for result in comparisons]
    p95 = max(residuals) if all(value is not None for value in residuals) else None
    p_a, n_a, dev_a = fit_plane(left)
    p_b, n_b, dev_b = fit_plane(right)
    enough_points = min(result.get("n_overlap", 0) for result in comparisons) >= 300
    passed = (enough_points and min(ratios) >= PLATE_MIN_OVERLAP_RATIO
              and p95 is not None and p95 <= DEPTH_LIMIT_MM)
    return {
        "p95_mm": p95, "pass": passed, "tol_p95_mm": DEPTH_LIMIT_MM, "voxel_mm": voxel_mm,
        "overlap_ratios": ratios, "min_overlap_ratio": PLATE_MIN_OVERLAP_RATIO,
        "primary_to_secondary": forward, "secondary_to_primary": backward,
        "selected_points": [len(left), len(right)], "plane_angle_deg": normal_angle(n_a, n_b),
        "plane_fit_p95_mm": [dev_a, dev_b],
        "cross_plane_p95_mm": [
            float(np.percentile(np.abs((right-p_a) @ n_a), 95)),
            float(np.percentile(np.abs((left-p_b) @ n_b), 95)),
        ],
    }


def measured_scale_offset(value):
    if type(value) not in (float, int) or not SCALE_MIN_OFFSET_MM <= value <= SCALE_MAX_OFFSET_MM:
        raise ValueError("请输入由量具确认的平板法向位移，范围为 50–500 mm。")
    return float(value)


def scale_plane(points):
    center, normal, p95 = fit_plane(points)
    return {"center_mm": center.tolist(), "normal": normal.tolist(), "flatness_p95_mm": p95}


def compare_scale_planes(first, second, nominal_mm):
    """Compare two measured planes along the first plane's normal in each depth frame."""
    nominal_mm = measured_scale_offset(nominal_mm)
    result = []
    for a, b in zip(first, second):
        n_a, n_b = np.asarray(a["normal"]), np.asarray(b["normal"])
        angle = normal_angle(n_a, n_b)
        alignment = float(n_a @ n_b)
        delta = np.asarray(b["center_mm"]) - np.asarray(a["center_mm"])
        measured = abs(float(delta @ n_b) / alignment) if abs(alignment) > 1e-6 else None
        error = abs(measured-nominal_mm)/nominal_mm*100 if measured is not None else None
        result.append({"measured_mm": measured, "relative_error_pct": error,
                       "angle_change_deg": angle,
                       "pass": angle <= SCALE_ANGLE_LIMIT_DEG and error is not None and error <= SCALE_LIMIT_PCT})
    return {"pass": all(view["pass"] for view in result), "limit_pct": SCALE_LIMIT_PCT,
            "nominal_mm": nominal_mm, "views": result}


def scale_offset_diagnostic(result):
    """Find the common reference interval for a failed scale check, without rescoring it."""
    if not result or result.get("pass") is not False:
        return None
    views = result.get("views", [])
    nominal = result.get("nominal_mm")
    limit_pct = result.get("limit_pct", SCALE_LIMIT_PCT)
    if (len(views) != 2 or type(nominal) not in (float, int)
            or not SCALE_MIN_OFFSET_MM <= nominal <= SCALE_MAX_OFFSET_MM
            or type(limit_pct) not in (float, int) or not 0 <= limit_pct < 100):
        return None
    low = max(SCALE_MIN_OFFSET_MM, nominal - SCALE_DIAGNOSTIC_RADIUS_MM)
    high = min(SCALE_MAX_OFFSET_MM, nominal + SCALE_DIAGNOSTIC_RADIUS_MM)
    measured = [view.get("measured_mm") for view in views]
    angles = [view.get("angle_change_deg") for view in views]
    detail = {"entered_mm": nominal, "measured_mm": measured, "window_mm": [low, high]}
    if any(type(angle) in (float, int) and angle > SCALE_ANGLE_LIMIT_DEG for angle in angles):
        return {**detail, "status": "parallelism"}
    if (any(type(angle) not in (float, int) or not isfinite(angle) for angle in angles)
            or any(type(value) not in (float, int) or not isfinite(value) or value <= 0 for value in measured)):
        return {**detail, "status": "unavailable"}

    # |measured - reference| / reference <= limit gives one interval per view.
    tolerance = limit_pct / 100
    lower = max(low, *(value / (1 + tolerance) for value in measured))
    upper = min(high, *(value / (1 - tolerance) for value in measured))
    if lower > upper:
        return {**detail, "status": "no_match"}
    return {**detail, "status": "match", "candidate_mm": [lower, upper]}


def pixels_on_plane(factory, normalized, to_primary, ref, *, plane_offset_mm=0):
    """Project normalized image points onto an offset plane along camera rays."""
    info = json.loads(read_json(factory))
    image_size = [info["rgb_intrinsic"]["width"], info["rgb_intrinsic"]["height"]]
    K, dist = _load_intrinsics(factory)
    color_to_local = np.linalg.inv(_load_transform_d2c(factory))
    color_to_primary = to_primary @ color_to_local
    pixels = (np.asarray(normalized)*image_size).reshape(-1, 1, 2).astype(float)
    uv = cv2.undistortPoints(pixels, K, dist).reshape(-1, 2)
    rays = np.c_[uv, np.ones(len(uv))] @ color_to_primary[:3, :3].T
    origin = color_to_primary[:3, 3]
    denom = rays @ ref.normal
    if np.any(np.abs(denom) < 1e-5):
        raise ValueError("平板接近掠射，无法建立固定采样区。")
    distance = ((ref.center-origin) @ ref.normal + plane_offset_mm) / denom
    if np.any(distance <= 0) or np.any(distance > 2000):
        raise ValueError("选区投影超出工作距离，请检查参考面和选区。")
    return origin + distance[:, None]*rays
