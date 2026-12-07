"""Standalone physical-specimen flatness inspection built on a measured reference plate."""

from __future__ import annotations

import csv
import json
import math
import re
import shutil
from datetime import datetime
from math import ceil, floor
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import cv2
import numpy as np

from calibrate_intrinsics import _load_intrinsics, _load_transform_d2c
from sfa.figures import setup_matplotlib
from sfa.surface import ReferenceSurface
from .depth_preview import ROLES, depth_frames, render_depth_pair, representative_depth, valid_depth
from .geometry import color_roi_points, fit_plane, roi_vertices, write_json

FLATNESS_SESSION_ID = re.compile(r"\d{8}_\d{6}_\d{6}_[0-9a-f]{8}")
FLATNESS_ITEM_ID = re.compile(r"f\d{3}_[0-9a-f]{8}")
DEFAULT_BOX = [0.25, 0.25, 0.75, 0.75]
GRID_STEP_MM = 5.0
SEGMENT_MM = 20.0
VIEW_MODES = ("V1", "dual")
_UNSET = object()


def _save_color_preview(raw_dir: Path, output: Path, jpeg: bytes | None, factory: Path | None) -> str | None:
    if not jpeg:
        return None
    if factory is not None:
        try:
            image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            rgb = json.loads(factory.read_text(encoding="utf-8"))["rgb_intrinsic"]
            matrix, distortion = _load_intrinsics(factory)
            transform = _load_transform_d2c(factory)
            if (image is None or image.shape[:2] != (rgb["height"], rgb["width"])
                    or transform is None or not np.isfinite(transform).all()):
                raise ValueError("彩色帧与机内标定参数不匹配。")

            meta = json.loads((raw_dir / "meta.json").read_text(encoding="utf-8"))
            intr = meta["intrinsics"]
            depth, _ = representative_depth(raw_dir / "depth_stack.npy")
            rows, cols = np.nonzero((depth >= 200.0) & (depth <= 1500.0))
            z = depth[rows, cols]
            if not z.size:
                raise ValueError("没有可投影的深度点。")
            points = np.column_stack(((cols - intr["cx"]) * z / intr["fx"],
                                      (rows - intr["cy"]) * z / intr["fy"], z))
            rotation = cv2.Rodrigues(transform[:3, :3])[0]
            pixels = cv2.projectPoints(points, rotation, transform[:3, 3], matrix, distortion)[0].reshape(-1, 2)
            valid = np.isfinite(pixels).all(axis=1) & (pixels >= 0).all(axis=1)
            valid &= (pixels <= [rgb["width"] - 1, rgb["height"] - 1]).all(axis=1)
            if not valid.any():
                raise ValueError("彩色和深度视野没有有效重叠。")
            lookup = np.full((*depth.shape, 2), -1, dtype=np.float32)
            lookup[rows[valid], cols[valid]] = pixels[valid]
            aligned = cv2.remap(image, lookup, None, cv2.INTER_LINEAR)
            ok, encoded = cv2.imencode(".jpg", aligned)
            if ok:
                output.write_bytes(encoded.tobytes())
                return "aligned"
        except (OSError, ValueError, KeyError, TypeError, cv2.error):
            pass
    output.write_bytes(jpeg)
    return "snapshot"


def _clean(value):
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, np.generic):
        return _clean(value.item())
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _validate_box(box) -> list[float]:
    if (
        not isinstance(box, (list, tuple))
        or len(box) != 4
        or any(type(v) not in (int, float) or not math.isfinite(v) or not 0.0 <= float(v) <= 1.0 for v in box)
        or float(box[0]) >= float(box[2])
        or float(box[1]) >= float(box[3])
    ):
        raise ValueError("请在 V1 选区图上拖动有效的矩形。")
    return [float(v) for v in box]


def _inside_outline(x, y, outline):
    keep = np.ones_like(x, dtype=bool)
    polygon = cv2.convexHull(np.asarray(outline, dtype=np.float32)).reshape(-1, 2)
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        dx, dy = b - a
        keep &= dx * (y - a[1]) - dy * (x - a[0]) >= -1e-7
    return keep


def _board_outline_in_depth(raw_dir, color_outline, factory):
    depth, _ = representative_depth(raw_dir / "depth_stack.npy")
    intr = json.loads((raw_dir / "meta.json").read_text(encoding="utf-8"))["intrinsics"]
    points, _ = color_roi_points(depth, intr, color_outline, factory)
    if len(points) < 200:
        raise ValueError("共同测量区内的有效深度点不足，请调整板的位置。")
    center, normal, _ = fit_plane(points)
    matrix, distortion = _load_intrinsics(factory)
    rgb = json.loads(factory.read_text(encoding="utf-8"))["rgb_intrinsic"]
    color_from_depth = _load_transform_d2c(factory)
    color_px = np.asarray(color_outline) * [rgb["width"], rgb["height"]]
    color_rays = cv2.undistortPoints(color_px.reshape(-1, 1, 2), matrix, distortion).reshape(-1, 2)
    depth_rays = np.c_[color_rays, np.ones(len(color_rays))] @ color_from_depth[:3, :3]
    origin = -color_from_depth[:3, :3].T @ color_from_depth[:3, 3]
    denom = depth_rays @ normal
    if np.any(np.abs(denom) < 1e-5):
        raise ValueError("板面角度过斜，无法投影共同选区。")
    depths = ((center - origin) @ normal) / denom
    vertices = origin + depth_rays * depths[:, None]
    if not np.isfinite(vertices).all() or np.any(vertices[:, 2] <= 0):
        raise ValueError("共同选区无法投影到有效深度范围。")
    xy = (vertices[:, :2] / vertices[:, 2:3] * [intr["fx"], intr["fy"]]
          + [intr["cx"], intr["cy"]]) / [depth.shape[1], depth.shape[0]]
    hull = cv2.convexHull(xy.astype(np.float32))
    _, clipped = cv2.intersectConvexConvex(hull, np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32))
    if clipped is None:
        raise ValueError("共同测量区超出 V1 深度视野。")
    outline = np.clip(clipped.reshape(-1, 2), 0, 1)
    box = _validate_box(np.r_[outline.min(axis=0), outline.max(axis=0)].astype(float).tolist())
    return box, outline.astype(float).tolist()


def _load_depth_cloud(raw_dir: Path, box: list[float] | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    stack_path = raw_dir / "depth_stack.npy"
    meta_path = raw_dir / "meta.json"
    if not stack_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError("找不到该次采集的原始深度数据。")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    intr = meta["intrinsics"]
    frames = depth_frames(stack_path)
    n_frames, height, width = frames.shape

    if box is not None:
        x1, y1, x2, y2 = _validate_box(box)
        c0, c1 = max(0, floor(x1 * width)), min(width, ceil(x2 * width))
        r0, r1 = max(0, floor(y1 * height)), min(height, ceil(y2 * height))
        if c1 <= c0 or r1 <= r0:
            raise ValueError("选区过小，请拖出更大的区域。")
    else:
        c0, c1, r0, r1 = 0, width, 0, height

    region = np.s_[:, r0:r1, c0:c1]
    sub_frames, sub_valid = valid_depth(stack_path, frames, region)
    sub_frames = np.asarray(sub_frames, dtype=np.float64)
    sub_valid = np.asarray(sub_valid, dtype=bool) & np.isfinite(sub_frames) & (sub_frames >= 200.0) & (sub_frames <= 1500.0)

    counts = sub_valid.sum(axis=0)
    stable = counts >= (n_frames + 1) // 2
    if not stable.any():
        return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.float64), {
            "intrinsics": intr,
            "width": int(width),
            "height": int(height),
            "frames": int(n_frames),
            "serial": str((meta.get("device") or {}).get("serial") or ""),
        }

    totals = np.sum(np.where(sub_valid, sub_frames, 0.0), axis=0)
    mean_z = np.zeros_like(totals)
    mean_z[stable] = totals[stable] / counts[stable]

    rows, cols = np.nonzero(stable)
    z_vals = mean_z[rows, cols]
    u_px = cols.astype(np.float64) + c0
    v_px = rows.astype(np.float64) + r0
    x_pts = (u_px - float(intr["cx"])) * z_vals / float(intr["fx"])
    y_pts = (v_px - float(intr["cy"])) * z_vals / float(intr["fy"])
    points = np.column_stack([x_pts, y_pts, z_vals])

    c_sel = counts[rows, cols].astype(np.float64)
    m_mean = z_vals[None, :]
    m_valid = sub_valid[:, rows, cols]
    sq = np.where(m_valid, (sub_frames[:, rows, cols] - m_mean) ** 2, 0.0)
    scale = float(meta.get("depth_scale_mm", 1.0))
    var_rand = np.where(c_sel >= 2, np.sum(sq, axis=0) / np.maximum(c_sel * (c_sel - 1.0), 1.0), 1.0)
    sigma = np.sqrt(var_rand + (scale ** 2) / 12.0)

    return points, sigma, {
        "intrinsics": intr,
        "width": int(width),
        "height": int(height),
        "frames": int(n_frames),
        "serial": str((meta.get("device") or {}).get("serial") or ""),
        "temperature_C": (meta.get("extra") or {}).get("temperature_after_C"),
    }


def _outline_uv(intr, selection, ref):
    """Project a normalized V1 depth selection onto the baseline reference plane."""
    w, h = float(intr["width"]), float(intr["height"])
    fx, fy, cx, cy = float(intr["fx"]), float(intr["fy"]), float(intr["cx"]), float(intr["cy"])
    corners_px = roi_vertices(selection) * [w, h]
    rays = np.array([[(px - cx) / fx, (py - cy) / fy, 1.0] for px, py in corners_px], dtype=np.float64)
    denom = rays @ ref.normal
    if np.any(np.abs(denom) < 1e-5):
        raise ValueError("基准台面接近掠射，无法建立平板网格。")
    t = (ref.center @ ref.normal) / denom
    if np.any(t <= 0) or np.any(t > 2000.0):
        raise ValueError("选区投影超出工作距离，请重新框选台面。")
    return np.column_stack(ref.to_uv(t[:, None] * rays))


def _grid_to_depth_box(ref: ReferenceSurface, grid: dict | None, intr: dict) -> list[float]:
    """Project a (u, v) grid corner set onto normalized V1 depth coordinates."""
    if not isinstance(grid, dict) or not grid.get("u") or not grid.get("v"):
        return list(DEFAULT_BOX)
    u_arr, v_arr = np.asarray(grid["u"], float), np.asarray(grid["v"], float)
    corners_u = np.array([u_arr[0], u_arr[-1], u_arr[-1], u_arr[0]], dtype=float)
    corners_v = np.array([v_arr[0], v_arr[0], v_arr[-1], v_arr[-1]], dtype=float)
    pts = ref.from_uv(corners_u, corners_v)
    if np.any(pts[:, 2] <= 50.0):
        return list(DEFAULT_BOX)
    w, h = float(intr["width"]), float(intr["height"])
    xs = (float(intr["fx"]) * pts[:, 0] / pts[:, 2] + float(intr["cx"])) / w
    ys = (float(intr["fy"]) * pts[:, 1] / pts[:, 2] + float(intr["cy"])) / h
    x1, x2 = float(np.clip(xs.min(), 0.02, 0.98)), float(np.clip(xs.max(), 0.02, 0.98))
    y1, y2 = float(np.clip(ys.min(), 0.02, 0.98)), float(np.clip(ys.max(), 0.02, 0.98))
    if x2 - x1 < 0.05 or y2 - y1 < 0.05:
        return list(DEFAULT_BOX)
    return [x1, y1, x2, y2]


def detect_specimen_box(
    raw_v1: Path,
    baseline: dict,
    *,
    min_height_mm: float = 2.5,
    max_height_mm: float = 250.0,
    inset_ratio: float = 0.08,
) -> list[float]:
    """Detect the dominant foreground specimen above the baseline plane and return an inset normalized ROI."""
    import cv2

    stack_path = raw_v1 / "depth_stack.npy"
    meta_path = raw_v1 / "meta.json"
    if not stack_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError("找不到该次采集的原始深度数据。")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    intr = meta["intrinsics"]
    frames = depth_frames(stack_path)
    n_frames, height, width = frames.shape
    sub_frames, sub_valid = valid_depth(stack_path, frames, np.s_[:, :, :])
    sub_frames = np.asarray(sub_frames, dtype=np.float64)
    sub_valid = np.asarray(sub_valid, dtype=bool) & np.isfinite(sub_frames) & (sub_frames >= 200.0) & (sub_frames <= 1500.0)

    counts = sub_valid.sum(axis=0)
    stable = counts >= (n_frames + 1) // 2
    if not stable.any():
        raise ValueError("未检测到明显高出台面（≥2.5 mm）的待测板，请直接在深度图上手动拖框。")

    totals = np.sum(np.where(sub_valid, sub_frames, 0.0), axis=0)
    rows, cols = np.nonzero(stable)
    z_vals = totals[rows, cols] / counts[rows, cols]
    x_pts = (cols.astype(np.float64) - float(intr["cx"])) * z_vals / float(intr["fx"])
    y_pts = (rows.astype(np.float64) - float(intr["cy"])) * z_vals / float(intr["fy"])
    pts = np.column_stack([x_pts, y_pts, z_vals])

    ref_base = ReferenceSurface(baseline["normal"], baseline["center_mm"], mode="fitted", label="平板基线")
    heights = ref_base.signed_distance(pts)
    fg = (heights >= float(min_height_mm)) & (heights <= float(max_height_mm))
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[rows[fg], cols[fg]] = 1

    kernel = np.ones((3, 3), dtype=np.uint8)
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    if num_labels <= 1:
        raise ValueError("未检测到明显高出台面（≥2.5 mm）的待测板，请直接在深度图上手动拖框。")

    areas = stats[1:, cv2.CC_STAT_AREA]
    best_idx = int(np.argmax(areas)) + 1
    best_area = int(stats[best_idx, cv2.CC_STAT_AREA])
    best_w = int(stats[best_idx, cv2.CC_STAT_WIDTH])
    best_h = int(stats[best_idx, cv2.CC_STAT_HEIGHT])
    min_area = max(400, int(0.005 * width * height))
    if best_area < min_area or best_w < 16 or best_h < 16:
        raise ValueError("未检测到明显高出台面（≥2.5 mm）的待测板，请直接在深度图上手动拖框。")

    comp_rows, comp_cols = np.nonzero(labels == best_idx)
    c0, c1 = np.percentile(comp_cols, [2.0, 98.0])
    r0, r1 = np.percentile(comp_rows, [2.0, 98.0])
    span_c = float(c1 - c0)
    span_r = float(r1 - r0)
    pad_c = min(max(3.0, float(inset_ratio) * span_c), max(0.0, (span_c - 12.0) / 2.0))
    pad_r = min(max(3.0, float(inset_ratio) * span_r), max(0.0, (span_r - 12.0) / 2.0))
    c0_in, c1_in = c0 + pad_c, c1 - pad_c
    r0_in, r1_in = r0 + pad_r, r1 - pad_r
    if c1_in - c0_in < 12.0 or r1_in - r0_in < 12.0:
        raise ValueError("未检测到明显高出台面（≥2.5 mm）的待测板，请直接在深度图上手动拖框。")

    x1 = float(np.clip(c0_in / float(width), 0.02, 0.98))
    y1 = float(np.clip(r0_in / float(height), 0.02, 0.98))
    x2 = float(np.clip(c1_in / float(width), 0.02, 0.98))
    y2 = float(np.clip(r1_in / float(height), 0.02, 0.98))
    return _validate_box([x1, y1, x2, y2])


def fit_baseline_plane(raw_v1: Path, box: list[float], *, outline=None) -> dict:
    """Fit the empty reference plate plane inside the V1 ROI."""
    clean_box = _validate_box(box)
    pts, _, info = _load_depth_cloud(raw_v1, clean_box)
    if outline is not None:
        intr = info["intrinsics"]
        x, y = ((pts[:, :2] / pts[:, 2:3] * [intr["fx"], intr["fy"]] + [intr["cx"], intr["cy"]])
                / [info["width"], info["height"]]).T
        pts = pts[_inside_outline(x, y, outline)]
    if len(pts) < 200:
        raise ValueError(f"基线选区内有效点不足（仅 {len(pts)} 点，需 ≥200 点），请重新框选空台面。")

    center, normal, _ = fit_plane(pts)
    if float(normal[2]) > 0:
        normal = -normal
    ref = ReferenceSurface(normal, center, mode="fitted", label="平板基线")
    d = ref.signed_distance(pts)
    u, v = ref.to_uv(pts)
    return _clean({
        "box": clean_box,
        "outline": outline,
        "width": info["width"],
        "height": info["height"],
        "frames": info["frames"],
        "serial": info["serial"],
        "intrinsics": info["intrinsics"],
        "center_mm": [float(x) for x in ref.center],
        "normal": [float(x) for x in ref.normal],
        "u_axis": [float(x) for x in ref.u_axis],
        "v_axis": [float(x) for x in ref.v_axis],
        "z_mm": float(np.median(pts[:, 2])),
        "pv_mm": float(np.max(d) - np.min(d)),
        "p95_abs_mm": float(np.percentile(np.abs(d), 95)),
        "rmse_mm": float(np.sqrt(np.mean(d ** 2))),
        "u_range": [float(u.min()), float(u.max())],
        "v_range": [float(v.min()), float(v.max())],
        "n_points": int(len(pts)),
    })


def _evaluate_three_rules_1d(
    coords_mm: np.ndarray,
    abs_err: np.ndarray,
    valid: np.ndarray,
    tol_mm: float,
    segment_mm: float = SEGMENT_MM,
) -> dict:
    """Compare overall P95, mean, and segmented P95 rules along a 1D scan profile."""
    valid_vals = abs_err[valid]
    has_missing = bool((~valid).any())
    if valid_vals.size == 0:
        return {
            "n_points": int(len(coords_mm)),
            "n_valid": 0,
            "has_missing": True,
            "overall": False,
            "average": False,
            "segmented": False,
            "overall_valid": False,
            "average_valid": False,
            "segmented_valid": False,
            "overall_p95_mm": None,
            "average_mean_mm": None,
            "segmented_worst_p95_mm": None,
            "disagreement": False,
            "summary": "剖面全缺测，三规则均不通过",
        }

    p95_valid = float(np.percentile(valid_vals, 95))
    mean_valid = float(np.mean(valid_vals))
    overall_valid = bool(p95_valid <= tol_mm)
    average_valid = bool(mean_valid <= tol_mm)

    c0 = float(coords_mm.min())
    seg_ids = np.floor((coords_mm - c0) / segment_mm + 1e-9).astype(int)
    seg_p95s: list[float] = []
    seg_pass_valid: list[bool] = []
    seg_pass_fail: list[bool] = []
    for sid in np.unique(seg_ids):
        sm = seg_ids == sid
        sv = abs_err[sm & valid]
        seg_missing = bool((sm & ~valid).any())
        if sv.size == 0:
            seg_pass_valid.append(True)
            seg_pass_fail.append(False)
            continue
        sp95 = float(np.percentile(sv, 95))
        seg_p95s.append(sp95)
        seg_pass_valid.append(bool(sp95 <= tol_mm))
        seg_pass_fail.append(bool((not seg_missing) and (sp95 <= tol_mm)))

    segmented_valid = bool(all(seg_pass_valid)) if seg_pass_valid else False
    worst_seg_p95 = float(max(seg_p95s)) if seg_p95s else None

    # 若含缺测，主口径按最不利判不通过；同时保留纯有效位三规则以便展示局部超限分歧
    overall = bool((not has_missing) and overall_valid)
    average = bool((not has_missing) and average_valid)
    segmented = bool((not has_missing) and segmented_valid)

    disagree_main = len({overall, average, segmented}) > 1
    disagree_valid = len({overall_valid, average_valid, segmented_valid}) > 1
    disagreement = bool(disagree_main or disagree_valid)

    if not segmented_valid and (overall_valid or average_valid):
        summary = "出现分歧：整体/平均达标，但分段检出局部超差"
    elif overall == average == segmented:
        summary = "三规则一致通过" if overall else "三规则一致超差"
    else:
        summary = "三规则结论存在分歧"

    return _clean({
        "n_points": int(len(coords_mm)),
        "n_valid": int(valid.sum()),
        "has_missing": has_missing,
        "overall": overall,
        "average": average,
        "segmented": segmented,
        "overall_valid": overall_valid,
        "average_valid": average_valid,
        "segmented_valid": segmented_valid,
        "overall_p95_mm": p95_valid,
        "average_mean_mm": mean_valid,
        "segmented_worst_p95_mm": worst_seg_p95,
        "n_segments": int(len(np.unique(seg_ids))),
        "disagreement": disagreement,
        "summary": summary,
    })


def _grid_view_metrics(
    pts_list: list[np.ndarray],
    sig_list: list[np.ndarray],
    ref_base: ReferenceSurface,
    u_centers: np.ndarray,
    v_centers: np.ndarray,
    step_mm: float,
    tol_mm: float,
    nominal_thickness_mm: float | None,
    outline_uv=None,
) -> tuple[dict, dict]:
    """Bin point clouds into a shared 2D (u, v) grid and evaluate specimen flatness."""
    nu, nv = len(u_centers), len(v_centers)
    u_min, v_min = float(u_centers[0] - step_mm / 2.0), float(v_centers[0] - step_mm / 2.0)
    UU, VV = np.meshgrid(u_centers, v_centers, indexing="ij")
    expected = np.ones((nu, nv), dtype=bool) if outline_uv is None else _inside_outline(UU, VV, outline_uv)

    # 先按视角在每个格子里计算中位高度，再用多视角 1/σ² 合成，避免未校准微差拉偏单边
    view_h = []
    view_w = []
    for pts, sig in zip(pts_list, sig_list):
        h_mat = np.full((nu, nv), np.nan, dtype=np.float64)
        w_mat = np.zeros((nu, nv), dtype=np.float64)
        if len(pts):
            pu, pv = ref_base.to_uv(pts)
            ph = ref_base.signed_distance(pts)
            iu = np.floor((pu - u_min) / step_mm).astype(int)
            iv = np.floor((pv - v_min) / step_mm).astype(int)
            inside = (iu >= 0) & (iu < nu) & (iv >= 0) & (iv < nv)
            if outline_uv is not None:
                inside &= _inside_outline(pu, pv, outline_uv)
                candidates = np.flatnonzero(inside)
                inside[candidates] &= expected[iu[candidates], iv[candidates]]
            if inside.any():
                iu_k, iv_k, ph_k, sig_k = iu[inside], iv[inside], ph[inside], sig[inside]
                flat = iu_k * nv + iv_k
                order = np.argsort(flat, kind="stable")
                flat_s = flat[order]
                ph_s = ph_k[order]
                sig_s = sig_k[order]
                uniq, start, cnt = np.unique(flat_s, return_index=True, return_counts=True)
                for cell, st, cn in zip(uniq, start, cnt):
                    vals = ph_s[st:st + cn]
                    sigs = sig_s[st:st + cn]
                    med = float(np.median(vals))
                    h_mat.flat[cell] = med
                    # 格内有效逆方差和近似
                    sig_med = max(float(np.median(sigs)), 0.02)
                    w_mat.flat[cell] = float(cn) / (sig_med ** 2)
        view_h.append(h_mat)
        view_w.append(w_mat)

    if len(view_h) == 1:
        h_base = view_h[0]
    else:
        w_sum = view_w[0] + view_w[1]
        h_base = np.full((nu, nv), np.nan, dtype=np.float64)
        both = (view_w[0] > 0) & (view_w[1] > 0)
        only0 = (view_w[0] > 0) & ~(view_w[1] > 0)
        only1 = (view_w[1] > 0) & ~(view_w[0] > 0)
        h_base[both] = (view_w[0][both] * view_h[0][both] + view_w[1][both] * view_h[1][both]) / w_sum[both]
        h_base[only0] = view_h[0][only0]
        h_base[only1] = view_h[1][only1]

    valid_mask = np.isfinite(h_base)
    n_cells = int(expected.sum())
    n_valid = int(valid_mask.sum())
    if n_valid < 6:
        raise ValueError(f"待测板面有效网格不足（仅 {n_valid}/{n_cells} 格，需 ≥6 格），请重新框选板面。")

    A = np.column_stack([UU[valid_mask], VV[valid_mask], np.ones(n_valid, dtype=np.float64)])
    coef, *_ = np.linalg.lstsq(A, h_base[valid_mask], rcond=None)
    h_plane = coef[0] * UU + coef[1] * VV + coef[2]
    d_flat = np.where(valid_mask, h_base - h_plane, np.nan)

    d_vals = d_flat[valid_mask]
    h_vals = h_base[valid_mask]
    pv_mm = float(np.max(d_vals) - np.min(d_vals))
    max_pos = float(np.max(d_vals))
    min_neg = float(np.min(d_vals))
    p95_abs = float(np.percentile(np.abs(d_vals), 95))
    rmse_mm = float(np.sqrt(np.mean(d_vals ** 2)))
    over_cells = int(np.sum(np.abs(d_vals) > tol_mm))
    height_median = float(np.median(h_vals))
    height_pv = float(np.max(h_vals) - np.min(h_vals))
    thickness_err = None if nominal_thickness_mm is None else float(height_median - nominal_thickness_mm)

    # 选出穿过绝对偏差最大点的一条 1D 剖面（沿较长边方向取整行或整列）
    abs_d = np.where(valid_mask, np.abs(d_flat), -1.0)
    max_iu, max_iv = np.unravel_index(int(np.argmax(abs_d)), abs_d.shape)
    if nu >= nv:
        prof_axis = "u"
        prof_index = int(max_iv)
        prof_coords = u_centers
        prof_vals = d_flat[:, max_iv]
        prof_valid = valid_mask[:, max_iv]
        prof_expected = expected[:, max_iv]
    else:
        prof_axis = "v"
        prof_index = int(max_iu)
        prof_coords = v_centers
        prof_vals = d_flat[max_iu, :]
        prof_valid = valid_mask[max_iu, :]
        prof_expected = expected[max_iu, :]

    prof_coords, prof_vals, prof_valid = (v[prof_expected] for v in (prof_coords, prof_vals, prof_valid))
    rules = _evaluate_three_rules_1d(prof_coords, np.abs(prof_vals), prof_valid, tol_mm, SEGMENT_MM)

    metrics = _clean({
        "n_cells": n_cells,
        "n_valid": n_valid,
        "coverage": float(n_valid / n_cells),
        "missing_rate": float(1.0 - n_valid / n_cells),
        "pv_mm": pv_mm,
        "max_pos_mm": max_pos,
        "min_neg_mm": min_neg,
        "p95_abs_mm": p95_abs,
        "rmse_mm": rmse_mm,
        "over_tol_cells": over_cells,
        "over_tol_ratio": float(over_cells / n_valid),
        "height_median_mm": height_median,
        "height_pv_mm": height_pv,
        "thickness_err_mm": thickness_err,
        "profile_axis": prof_axis,
        "profile_index": prof_index,
        "rules": rules,
    })
    arrays = {
        "u_centers": u_centers,
        "v_centers": v_centers,
        "h_base": h_base,
        "d_flat": d_flat,
        "valid": valid_mask,
        "expected": expected,
        "prof_coords": prof_coords,
        "prof_vals": prof_vals,
    }
    return metrics, arrays


def analyze_specimen(
    raw_dirs: dict[str, Path],
    baseline: dict,
    box: list[float],
    *,
    transform_v2_to_v1: np.ndarray | None,
    tolerance_mm: float = 1.0,
    nominal_thickness_mm: float | None = None,
    step_mm: float = GRID_STEP_MM,
    outline=None,
) -> tuple[dict, dict]:
    """Analyze a physical specimen placed on top of the baseline reference plate."""
    if not isinstance(tolerance_mm, (int, float)) or not 0.05 <= float(tolerance_mm) <= 50.0:
        raise ValueError("平整度容差须在 0.05–50 mm 之间。")
    if nominal_thickness_mm is not None and (
        not isinstance(nominal_thickness_mm, (int, float)) or not 0.0 <= float(nominal_thickness_mm) <= 200.0
    ):
        raise ValueError("标称厚度须在 0–200 mm 之间。")

    clean_box = _validate_box(box)
    ref_base = ReferenceSurface(baseline["normal"], baseline["center_mm"], mode="fitted", label="平板基线")

    pts_v1, sig_v1, info_v1 = _load_depth_cloud(raw_dirs["V1"], clean_box if outline is None else None)
    footprint = _outline_uv(info_v1["intrinsics"], clean_box if outline is None else outline, ref_base)
    u_min, v_min = footprint.min(axis=0)
    u_max, v_max = footprint.max(axis=0)
    outline_uv = footprint if outline is not None else None
    nu = max(int(math.floor((u_max - u_min) / step_mm)), 1)
    nv = max(int(math.floor((v_max - v_min) / step_mm)), 1)
    if nu < 4 or nv < 4:
        raise ValueError("框选区域物理尺寸过小（需至少覆盖 20×20 mm），请拖大一些。")
    u_centers = u_min + (np.arange(nu, dtype=np.float64) + 0.5) * step_mm
    v_centers = v_min + (np.arange(nv, dtype=np.float64) + 0.5) * step_mm

    p1_metrics, p1_grid = _grid_view_metrics(
        [pts_v1], [sig_v1], ref_base, u_centers, v_centers, step_mm, float(tolerance_mm), nominal_thickness_mm, outline_uv
    )
    views_metrics = {"primary": p1_metrics}
    grids = {"primary": p1_grid}

    if "V2" in raw_dirs and transform_v2_to_v1 is not None:
        pts_v2_cam, sig_v2, _ = _load_depth_cloud(raw_dirs["V2"], None)
        T = np.asarray(transform_v2_to_v1, dtype=np.float64).reshape(4, 4)
        pts_v2 = pts_v2_cam @ T[:3, :3].T + T[:3, 3] if len(pts_v2_cam) else pts_v2_cam
        du_metrics, du_grid = _grid_view_metrics(
            [pts_v1, pts_v2], [sig_v1, sig_v2], ref_base, u_centers, v_centers, step_mm,
            float(tolerance_mm), nominal_thickness_mm, outline_uv
        )
        views_metrics["dual"] = du_metrics
        grids["dual"] = du_grid

    summary = _clean({
        "box": clean_box,
        "outline": outline,
        "step_mm": float(step_mm),
        "tolerance_mm": float(tolerance_mm),
        "nominal_thickness_mm": None if nominal_thickness_mm is None else float(nominal_thickness_mm),
        "u_range": [float(u_centers[0] - step_mm / 2.0), float(u_centers[-1] + step_mm / 2.0)],
        "v_range": [float(v_centers[0] - step_mm / 2.0), float(v_centers[-1] + step_mm / 2.0)],
        "views": views_metrics,
    })
    return summary, grids


def plot_flatness_2d(summary: dict, grids: dict, out_path: Path) -> None:
    """Render 2D flatness deviation heatmap, height map relative to baseline, and worst-line profile."""
    setup_matplotlib()
    import matplotlib.pyplot as plt

    main_key = "dual" if "dual" in grids else "primary"
    main_label = "双视角" if main_key == "dual" else "主视角"
    g = grids[main_key]
    m = summary["views"][main_key]
    tol = float(summary["tolerance_mm"])

    u_c, v_c = g["u_centers"], g["v_centers"]
    step = float(summary["step_mm"])
    # 当长边沿 v 轴时（v 指向相机左侧、u 指向远侧），以 -v 为横轴左→右、u 为纵轴近→远绘制，与实拍视角同向横置
    landscape_v = len(v_c) > len(u_c)
    if landscape_v:
        d_plot = g["d_flat"][:, ::-1]
        h_plot = g["h_base"][:, ::-1]
        extent = [-v_c[-1] - step / 2, -v_c[0] + step / 2, u_c[0] - step / 2, u_c[-1] + step / 2]
        x_label, y_label = "横向 -v (左→右, mm)", "纵深 u (近→远, mm)"
    else:
        d_plot = g["d_flat"].T
        h_plot = g["h_base"].T
        extent = [u_c[0] - step / 2, u_c[-1] + step / 2, v_c[0] - step / 2, v_c[-1] + step / 2]
        x_label, y_label = "u (mm)", "v (mm)"

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.1), dpi=160)

    # 1) 板面自身平整度热力图
    vmax = max(tol * 1.5, float(np.nanmax(np.abs(d_plot))) if np.isfinite(d_plot).any() else 1.0, 0.5)
    cmap_div = plt.get_cmap("RdBu_r").with_extremes(bad="#f3b3c3")
    im1 = axes[0].imshow(np.ma.masked_invalid(d_plot), origin="lower", extent=extent,
                         cmap=cmap_div, vmin=-vmax, vmax=vmax, aspect="equal")
    over = np.isfinite(g["d_flat"]) & (np.abs(g["d_flat"]) > tol)
    if over.any():
        ou, ov = np.nonzero(over)
        ox = -v_c[ov] if landscape_v else u_c[ou]
        oy = u_c[ou] if landscape_v else v_c[ov]
        axes[0].scatter(ox, oy, s=18, c="#111827", marker="x", linewidths=1.0, label="超容差格")
        axes[0].legend(loc="upper right", fontsize=8)
    fig.colorbar(im1, ax=axes[0], fraction=0.042, pad=0.035, label="相对拟合面偏差 (mm)")
    axes[0].set_title(f"{main_label}自身平整度\nPV={m['pv_mm']:.2f} mm · P95={m['p95_abs_mm']:.2f} mm · 超差={m['over_tol_ratio']*100:.1f}%")
    axes[0].set_xlabel(x_label)
    axes[0].set_ylabel(y_label)

    # 2) 相对基线台面的高度/厚度分布
    cmap_h = plt.get_cmap("viridis").with_extremes(bad="#f3b3c3")
    im2 = axes[1].imshow(np.ma.masked_invalid(h_plot), origin="lower", extent=extent,
                         cmap=cmap_h, aspect="equal")
    fig.colorbar(im2, ax=axes[1], fraction=0.042, pad=0.035, label="相对基线高度 (mm)")
    axes[1].set_title(f"相对基线台面高度\n中位高度={m['height_median_mm']:.2f} mm · 总翘起={m['height_pv_mm']:.2f} mm")
    axes[1].set_xlabel(x_label)
    axes[1].set_ylabel(y_label)

    # 3) 最差剖面曲线与三规则判定
    axis_name = m["profile_axis"]
    p_idx = int(m["profile_index"])
    flip_prof = landscape_v and axis_name == "v"
    for key, label, color, ls in (("primary", "V1 主视角", "#2563eb", "--"), ("dual", "双视角", "#16a34a", "-")):
        if key not in grids:
            continue
        gk = grids[key]
        vals = gk["d_flat"][:, p_idx] if axis_name == "u" else gk["d_flat"][p_idx, :]
        coords = gk["u_centers"] if axis_name == "u" else gk["v_centers"]
        if flip_prof:
            coords = -coords[::-1]
            vals = vals[::-1]
        axes[2].plot(coords, vals, marker="o", ms=3.5, lw=1.6, linestyle=ls, color=color, label=label)
    axes[2].axhline(tol, color="#dc2626", ls="--", lw=1.2, label=f"±容差 ({tol:g} mm)")
    axes[2].axhline(-tol, color="#dc2626", ls="--", lw=1.2)
    axes[2].axhline(0.0, color="#6b7280", ls=":", lw=0.9)
    prof_lbl = "横向 -v (左→右, mm)" if flip_prof else f"{axis_name} (mm)"
    axes[2].set_title(f"最差剖面（沿 {'横向' if flip_prof else axis_name}）\n{m['rules']['summary']}")
    axes[2].set_xlabel(prof_lbl)
    axes[2].set_ylabel("平面偏差 (mm)")
    axes[2].grid(True, alpha=0.25)
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_flatness_3d(summary: dict, grids: dict, out_path: Path) -> None:
    """Render 3D surface relief plot of specimen flatness (primary vs dual when available)."""
    setup_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib import cm
    from matplotlib.colors import Normalize

    keys = [k for k in ("primary", "dual") if k in grids]
    fig = plt.figure(figsize=(6.4 * len(keys), 4.8), dpi=160)
    all_vals = np.concatenate([grids[k]["d_flat"][np.isfinite(grids[k]["d_flat"])] for k in keys])
    tol = float(summary["tolerance_mm"])
    vmax = max(tol * 1.5, float(np.max(np.abs(all_vals))) if all_vals.size else 1.0, 0.5)
    norm = Normalize(vmin=-vmax, vmax=vmax)
    cmap = plt.get_cmap("RdBu_r")

    for idx, key in enumerate(keys, 1):
        ax = fig.add_subplot(1, len(keys), idx, projection="3d")
        g = grids[key]
        m = summary["views"][key]
        UU, VV = np.meshgrid(g["u_centers"], g["v_centers"], indexing="ij")
        Z = g["d_flat"]
        # 无效格在 plot_surface 用 NaN 跳过或掩码色
        Z_plot = np.where(np.isfinite(Z), Z, np.nan)
        colors = cmap(norm(np.where(np.isfinite(Z), Z, 0.0)))
        colors[~np.isfinite(Z)] = (0.95, 0.70, 0.76, 0.25)
        ax.plot_surface(UU, VV, np.nan_to_num(Z_plot, nan=0.0), facecolors=colors,
                        rstride=1, cstride=1, linewidth=0.25, edgecolor="#00000022", antialiased=True, shade=False)
        ax.set_zlim(-vmax * 1.15, vmax * 1.15)
        label = "V1 主视角" if key == "primary" else "双视角融合"
        ax.set_title(f"{label} · 三维平整度起伏\n覆盖 {m['coverage']*100:.1f}% · PV {m['pv_mm']:.2f} mm")
        ax.set_xlabel("u (mm)")
        ax.set_ylabel("v (mm)")
        ax.set_zlabel("偏差 (mm)")
        ax.view_init(elev=30, azim=-55)

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    fig.subplots_adjust(left=0.03, right=0.87, top=0.84, bottom=0.06, wspace=0.14)
    cax = fig.add_axes([0.89, 0.16, 0.018, 0.64])
    fig.colorbar(sm, cax=cax, label="相对拟合面偏差 (mm)")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


class FlatnessDemos:
    """Manage standalone physical-specimen flatness inspection sessions under data/flatness_demo/."""

    def __init__(self, root: Path):
        self.root = Path(root) / "data" / "flatness_demo"

    def _session_dir(self, session_id: str) -> Path:
        if not isinstance(session_id, str) or not FLATNESS_SESSION_ID.fullmatch(session_id):
            raise FileNotFoundError
        return self.root / session_id

    def _read_session(self, session_id: str) -> dict:
        folder = self._session_dir(session_id)
        manifest = folder / "session.json"
        if not manifest.is_file():
            raise FileNotFoundError
        return json.loads(manifest.read_text(encoding="utf-8"))

    def current(self) -> dict | None:
        if not self.root.is_dir():
            return None
        for manifest in sorted(self.root.glob("*/session.json"), reverse=True):
            if not FLATNESS_SESSION_ID.fullmatch(manifest.parent.name):
                continue
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
                if data.get("id") == manifest.parent.name:
                    return data
            except (OSError, ValueError, TypeError):
                continue
        return None

    def create(self, note: str = "", calib_version: str | None = None, transform_v2_to_v1: np.ndarray | None = None) -> dict:
        now = datetime.now().astimezone()
        session_id = f"{now:%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}"
        folder = self.root / session_id
        folder.mkdir(parents=True, exist_ok=True)
        data = {
            "id": session_id,
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
            "note": str(note or "").strip()[:80],
            "calib_version": calib_version,
            "transform_v2_to_v1": (
                np.asarray(transform_v2_to_v1, dtype=float).reshape(4, 4).ravel().tolist()
                if transform_v2_to_v1 is not None else None
            ),
            "baseline": None,
            "specimens": [],
        }
        write_json(folder / "session.json", data)
        return data

    def capture_baseline(
        self,
        cameras,
        serial_map: dict[str, str],
        view_mode: str,
        box: list[float] | None,
        progress,
        *,
        calib_version: str | None = None,
        transform_v2_to_v1: np.ndarray | None = None,
        color_frame: bytes | None = None,
        color_factory: Path | None = None,
        board_selection: dict | None = None,
    ) -> dict:
        if view_mode not in VIEW_MODES:
            raise ValueError("采集视角须为 V1 或 dual。")
        if not serial_map.get("V1"):
            raise ValueError("请先连接主相机 V1。")
        if view_mode == "dual" and (not serial_map.get("V2") or transform_v2_to_v1 is None):
            raise ValueError("双视角实物检验需要 V2 在线且有已验收的双机外参。")

        clean_box = _validate_box(box if box is not None else DEFAULT_BOX)
        current = self.current()
        if current is None:
            current = self.create(calib_version=calib_version, transform_v2_to_v1=transform_v2_to_v1)
        elif transform_v2_to_v1 is not None:
            current["calib_version"] = calib_version
            current["transform_v2_to_v1"] = np.asarray(transform_v2_to_v1, dtype=float).reshape(4, 4).ravel().tolist()

        folder = self._session_dir(current["id"])
        roles = ROLES if view_mode == "dual" else ("V1",)
        with TemporaryDirectory(prefix="pending-base-", dir=folder) as temp:
            stage = Path(temp)
            paths = []
            raw_dirs = {}
            for role in roles:
                progress(f"平板基线：正在采集 {role} 空台面深度。")
                cap = cameras.capture_plate(serial_map[role], stage, f"baseline_{role}", progress=progress)
                raw_dirs[role] = cap
                paths.append(cap / "depth_stack.npy")
            outline = None
            if board_selection is not None:
                progress("正在将彩色识别范围投影到 V1 深度图。")
                clean_box, outline = _board_outline_in_depth(raw_dirs["V1"], board_selection["rois"][0], color_factory)
            baseline = fit_baseline_plane(raw_dirs["V1"], clean_box, outline=outline)
            if board_selection is not None:
                baseline["board_face"] = "back"
            _, images = render_depth_pair(paths)
            prepared = stage / "baseline"
            prepared.mkdir()
            baseline["color_preview"] = _save_color_preview(
                raw_dirs["V1"], prepared / "V1_color.jpg", color_frame, color_factory,
            )
            for role, (png, _) in zip(roles, images):
                (prepared / f"{role}.png").write_bytes(png)
                shutil.move(str(raw_dirs[role]), str(prepared / f"raw_{role}"))
            base_dir = folder / "baseline"
            if base_dir.exists():
                shutil.rmtree(base_dir)
            prepared.rename(base_dir)

        baseline["view_mode"] = view_mode
        current["baseline"] = baseline
        current["updated_at"] = datetime.now().astimezone().isoformat()
        write_json(folder / "session.json", current)
        return current

    def update_baseline_roi(self, session_id: str, box: list[float]) -> dict:
        data = self._read_session(session_id)
        previous = data.get("baseline")
        if not previous:
            raise ValueError("请先采集空台面平板基线。")
        folder = self._session_dir(session_id)
        baseline = fit_baseline_plane(folder / "baseline" / "raw_V1", box)
        baseline["view_mode"] = previous.get("view_mode", "V1")
        for key in ("color_preview", "source"):
            if key in previous:
                baseline[key] = previous[key]
        data["baseline"] = baseline
        data["updated_at"] = datetime.now().astimezone().isoformat()
        write_json(folder / "session.json", data)
        return data

    def _write_specimen_outputs(self, item_dir: Path, item_id: str, name: str, summary: dict, grids: dict) -> None:
        plot_flatness_2d(summary, grids, item_dir / "2d.png")
        plot_flatness_3d(summary, grids, item_dir / "3d.png")
        write_json(item_dir / "report.json", {"id": item_id, "name": name, **summary})

        csv_path = item_dir / "grid.csv"
        fieldnames = ["view", "u_mm", "v_mm", "h_base_mm", "d_flat_mm", "valid"]
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for view_name, g in grids.items():
                for iu, u in enumerate(g["u_centers"]):
                    for iv, v in enumerate(g["v_centers"]):
                        if not g["expected"][iu, iv]:
                            continue
                        ok = bool(g["valid"][iu, iv])
                        writer.writerow({
                            "view": view_name,
                            "u_mm": round(float(u), 3),
                            "v_mm": round(float(v), 3),
                            "h_base_mm": round(float(g["h_base"][iu, iv]), 4) if ok else "NA",
                            "d_flat_mm": round(float(g["d_flat"][iu, iv]), 4) if ok else "NA",
                            "valid": 1 if ok else 0,
                        })

    def capture_specimen(
        self,
        cameras,
        serial_map: dict[str, str],
        view_mode: str,
        name: str,
        tolerance_mm: float,
        nominal_thickness_mm: float | None,
        progress,
        *,
        transform_v2_to_v1: np.ndarray | None = None,
        color_frame: bytes | None = None,
        color_factory: Path | None = None,
    ) -> dict:
        if view_mode not in VIEW_MODES:
            raise ValueError("采集视角须为 V1 或 dual。")
        current = self.current()
        if not current or not current.get("baseline"):
            raise ValueError("请先采集空台面平板基线。")

        T = transform_v2_to_v1 if transform_v2_to_v1 is not None else current.get("transform_v2_to_v1")
        if view_mode == "dual" and (not serial_map.get("V2") or T is None):
            raise ValueError("双视角实物检验需要 V2 在线且有已验收的双机外参。")

        folder = self._session_dir(current["id"])
        specimens = current.setdefault("specimens", [])
        item_id = f"f{len(specimens) + 1:03d}_{uuid4().hex[:8]}"
        roles = ROLES if view_mode == "dual" else ("V1",)
        clean_name = str(name or "待测板件").strip()[:60] or "待测板件"

        with TemporaryDirectory(prefix="pending-spec-", dir=folder) as temp:
            stage = Path(temp)
            paths = []
            raw_dirs = {}
            for role in roles:
                progress(f"待测板件：正在采集 {role} 深度。")
                cap = cameras.capture_plate(serial_map[role], stage, f"{item_id}_{role}", progress=progress)
                raw_dirs[role] = cap
                paths.append(cap / "depth_stack.npy")
            _, images = render_depth_pair(paths)

            item_dir = folder / "specimens" / item_id
            item_dir.mkdir(parents=True, exist_ok=True)
            saved_raw = {}
            for role, (png, _) in zip(roles, images):
                (item_dir / f"preview_{role}.png").write_bytes(png)
                dest = item_dir / f"raw_{role}"
                shutil.move(str(raw_dirs[role]), str(dest))
                saved_raw[role] = dest

            box = list(current["baseline"]["box"])
            summary, grids = analyze_specimen(
                saved_raw,
                current["baseline"],
                box,
                transform_v2_to_v1=T if view_mode == "dual" else None,
                tolerance_mm=tolerance_mm,
                nominal_thickness_mm=nominal_thickness_mm,
                outline=current["baseline"].get("outline"),
            )
            self._write_specimen_outputs(item_dir, item_id, clean_name, summary, grids)
            color_preview = _save_color_preview(
                saved_raw["V1"], item_dir / "V1_color.jpg", color_frame, color_factory,
            )

        specimens.append({
            "id": item_id,
            "captured_at": datetime.now().astimezone().isoformat(),
            "name": clean_name,
            "view_mode": view_mode,
            "width": images[0][1]["width"],
            "height": images[0][1]["height"],
            "color_preview": color_preview,
            **summary,
        })
        current["updated_at"] = datetime.now().astimezone().isoformat()
        write_json(folder / "session.json", current)
        return current

    def update_specimen_roi(
        self,
        session_id: str,
        item_id: str,
        box: list[float] | None = None,
        tolerance_mm: float | None = None,
        nominal_thickness_mm=_UNSET,
    ) -> dict:
        if not isinstance(item_id, str) or not FLATNESS_ITEM_ID.fullmatch(item_id):
            raise FileNotFoundError
        data = self._read_session(session_id)
        item = next((s for s in data.get("specimens", []) if s.get("id") == item_id), None)
        if item is None:
            raise FileNotFoundError
        folder = self._session_dir(session_id)
        item_dir = folder / "specimens" / item_id
        raw_dirs = {"V1": item_dir / "raw_V1"}
        if (item_dir / "raw_V2").is_dir() and item.get("view_mode") == "dual":
            raw_dirs["V2"] = item_dir / "raw_V2"

        new_box = box if box is not None else item["box"]
        new_tol = item["tolerance_mm"] if tolerance_mm is None else float(tolerance_mm)
        new_thick = item.get("nominal_thickness_mm") if nominal_thickness_mm is _UNSET else nominal_thickness_mm
        summary, grids = analyze_specimen(
            raw_dirs,
            data["baseline"],
            new_box,
            transform_v2_to_v1=data.get("transform_v2_to_v1") if "V2" in raw_dirs else None,
            tolerance_mm=new_tol,
            nominal_thickness_mm=new_thick,
            outline=item.get("outline") if box is None else None,
        )
        self._write_specimen_outputs(item_dir, item_id, item["name"], summary, grids)
        item.update(summary)
        data["updated_at"] = datetime.now().astimezone().isoformat()
        write_json(folder / "session.json", data)
        return data

    def auto_box_specimen(
        self,
        session_id: str,
        item_id: str,
        *,
        tolerance_mm: float | None = None,
        nominal_thickness_mm=_UNSET,
    ) -> dict:
        if not isinstance(item_id, str) or not FLATNESS_ITEM_ID.fullmatch(item_id):
            raise FileNotFoundError
        data = self._read_session(session_id)
        if not data.get("baseline"):
            raise ValueError("请先采集空台面平板基线。")
        item = next((s for s in data.get("specimens", []) if s.get("id") == item_id), None)
        if item is None:
            raise FileNotFoundError
        folder = self._session_dir(session_id)
        raw_v1 = folder / "specimens" / item_id / "raw_V1"
        box = detect_specimen_box(raw_v1, data["baseline"])
        return self.update_specimen_roi(
            session_id,
            item_id,
            box=box,
            tolerance_mm=tolerance_mm,
            nominal_thickness_mm=nominal_thickness_mm,
        )

    def delete_specimen(self, session_id: str, item_id: str) -> dict:
        if not isinstance(item_id, str) or not FLATNESS_ITEM_ID.fullmatch(item_id):
            raise FileNotFoundError
        data = self._read_session(session_id)
        before = len(data.get("specimens", []))
        data["specimens"] = [s for s in data.get("specimens", []) if s.get("id") != item_id]
        if len(data["specimens"]) == before:
            raise FileNotFoundError
        folder = self._session_dir(session_id)
        data["updated_at"] = datetime.now().astimezone().isoformat()
        write_json(folder / "session.json", data)
        return data

    def artifact(self, session_id: str, kind: str, *parts: str) -> Path:
        folder = self._session_dir(session_id)
        if not (folder / "session.json").is_file():
            raise FileNotFoundError
        if kind == "baseline_preview" and len(parts) == 1 and parts[0] in ROLES:
            path = folder / "baseline" / f"{parts[0]}.png"
        elif kind == "baseline_color" and not parts:
            path = folder / "baseline" / "V1_color.jpg"
        elif kind == "specimen_preview" and len(parts) == 2:
            item_id, role = parts
            if not FLATNESS_ITEM_ID.fullmatch(item_id) or role not in ROLES:
                raise FileNotFoundError
            path = folder / "specimens" / item_id / f"preview_{role}.png"
        elif kind in ("chart_2d", "chart_3d", "grid_csv", "report_json", "specimen_color") and len(parts) == 1:
            item_id = parts[0]
            if not FLATNESS_ITEM_ID.fullmatch(item_id):
                raise FileNotFoundError
            names = {"chart_2d": "2d.png", "chart_3d": "3d.png", "grid_csv": "grid.csv",
                     "report_json": "report.json", "specimen_color": "V1_color.jpg"}
            path = folder / "specimens" / item_id / names[kind]
        else:
            raise FileNotFoundError
        if not path.is_file():
            raise FileNotFoundError
        return path
