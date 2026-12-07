"""Depth alignment checks using corresponding planar landmarks and diverse poses."""

from itertools import combinations

import numpy as np

from .geometry import ALIGNMENT_VOXEL_MM, DEPTH_LIMIT_MM, PLATE_MIN_OVERLAP_RATIO, fit_plane, normal_angle, pixels_on_plane, plate_result
from sfa.surface import ReferenceSurface

REQUIRED_POSES = 3
MIN_NORMAL_ANGLE_DEG = 10.0
MIN_NORMAL_SINGULAR_VALUE = 0.08
MIN_LANDMARK_SPACING_MM = 20.0


def translation_candidate(poses):
    """Estimate a shared translation from repeated common-region landmark pairs."""
    observations = []
    training = []
    for pose in poses:
        if pose.get("roi_source") != "a3_common_region":
            continue
        ratios = pose.get("overlap_ratios") or []
        if len(ratios) != 2 or min(ratios) < PLATE_MIN_OVERLAP_RATIO:
            continue
        left = np.asarray(pose.get("landmarks_v1_depth_mm"), dtype=float)
        right = np.asarray(pose.get("landmarks_v2_in_v1_mm"), dtype=float)
        if left.shape != (2, 3) or right.shape != (2, 3) or not np.isfinite([left, right]).all():
            continue
        observations.append(left - right)
        training.append(pose)
    if len(training) < 2:
        return {"reason": "至少用通用板的自动共同框选采两组，才能判断偏移是否稳定。"}
    if any(not 0 <= pose.get("plane_angle_deg", float("inf")) <= .5 for pose in training):
        return {"reason": "两路板面的夹角偏差偏大，请先检查支架和外参。"}

    vectors = np.vstack(observations)
    translation = np.median(vectors, axis=0)
    spread = float(np.max(np.linalg.norm(vectors - translation, axis=1)))
    if spread > DEPTH_LIMIT_MM or np.linalg.norm(translation) <= spread:
        return {"reason": "多组偏移的方向或幅度不一致，请先检查支架和取流设置。"}
    return {"training_poses": [pose["id"] for pose in training],
            "training_raw": [pose["raw"] for pose in training],
            "translation_v1_mm": translation.tolist(), "max_training_residual_mm": spread}


def landmark_selections(value, rois):
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("请在两路画面分别标记同一对物理特征 A、B。")
    for points, roi in zip(value, rois):
        if not isinstance(points, list) or len(points) != 2:
            raise ValueError("每路须按 A、B 顺序标记两个物理特征。")
        for point in points:
            if (not isinstance(point, list) or len(point) != 2
                    or any(type(x) not in (int, float) for x in point)
                    or not (roi[0] < point[0] < roi[2] and roi[1] < point[1] < roi[3])):
                raise ValueError("特征点须位于板面选区内部。")
        if np.linalg.norm(np.subtract(*points)) < .035:
            raise ValueError("两个特征在画面中太近，请标记两个相隔较远的物理位置。")
    return value


def local_plane(cloud):
    center, normal, _ = fit_plane(cloud)
    return ReferenceSurface(normal, center, mode="fitted")


def landmark_pose_result(clouds, factories, clicks, transform, *, voxel_mm=ALIGNMENT_VOXEL_MM):
    geometry = plate_result(*clouds, transform, voxel_mm=voxel_mm)
    references = [local_plane(cloud) for cloud in clouds]
    measured = [
        pixels_on_plane(factory, mark, np.eye(4), plane)
        for factory, mark, plane in zip(factories, clicks, references)
    ]
    secondary = measured[1] @ transform[:3, :3].T + transform[:3, 3]
    if min(np.linalg.norm(marks[1]-marks[0]) for marks in (measured[0], secondary)) < MIN_LANDMARK_SPACING_MM:
        raise ValueError("两标记实际距离不足 20 mm，请换一对相隔更远的特征。")
    errors = np.linalg.norm(measured[0]-secondary, axis=1)
    return {
        **geometry,
        "cloud_pass": geometry["pass"],
        "pass": bool(geometry["pass"] and np.max(errors) <= DEPTH_LIMIT_MM),
        "normal_v1": references[0].normal.tolist(),
        "landmarks_ab": clicks,
        "landmarks_v1_depth_mm": measured[0].tolist(),
        "landmarks_v2_in_v1_mm": secondary.tolist(),
        "landmark_errors_mm": errors.tolist(),
    }


def select_validated_poses(poses):
    for group in combinations((pose for pose in poses if pose["pass"]), REQUIRED_POSES):
        normals = np.asarray([pose["normal_v1"] for pose in group])
        if any(normal_angle(a,b) < MIN_NORMAL_ANGLE_DEG for a,b in combinations(normals,2)):
            continue
        if np.linalg.svd(normals, compute_uv=False)[-1] < MIN_NORMAL_SINGULAR_VALUE:
            continue
        return list(group)
    return []


def _pose_direction_label(normal_v1):
    """Turn a V1 plane normal into a readable board tilt description."""
    if not isinstance(normal_v1, (list, tuple)) or len(normal_v1) != 3:
        return "姿态记录"
    vec = np.asarray(normal_v1, dtype=float)
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm < 1e-6:
        return "姿态记录"
    vec = vec / norm
    tilt = float(np.degrees(np.arccos(np.clip(abs(vec[2]), 0.0, 1.0))))
    if tilt < 6.0:
        return "平放"
    if abs(vec[0]) >= abs(vec[1]):
        return f"左右倾斜约 {tilt:.0f}°"
    return f"前后倾斜约 {tilt:.0f}°"


def _pose_failure_reasons(pose):
    """Explain which alignment thresholds failed on a single plate pose."""
    reasons = []
    tol = pose.get("tol_p95_mm", DEPTH_LIMIT_MM)
    p95 = pose.get("p95_mm")
    if isinstance(p95, (int, float)) and np.isfinite(p95) and p95 > tol:
        reasons.append(f"点云 P95 {p95:.2f} mm（要求 ≤{tol:g} mm）")
    ratios = pose.get("overlap_ratios") or []
    if len(ratios) == 2 and any(not isinstance(r, (int, float)) or not np.isfinite(r) or r < PLATE_MIN_OVERLAP_RATIO for r in ratios):
        text = " / ".join(f"{r * 100:.0f}%" if isinstance(r, (int, float)) and np.isfinite(r) else "—" for r in ratios)
        reasons.append(f"重叠率 {text}（要求各 ≥{PLATE_MIN_OVERLAP_RATIO * 100:.0f}%）")
    errors = pose.get("landmark_errors_mm") or []
    if errors and any(not isinstance(e, (int, float)) or not np.isfinite(e) or e > DEPTH_LIMIT_MM for e in errors):
        text = " / ".join(f"{e:.2f}" if isinstance(e, (int, float)) and np.isfinite(e) else "—" for e in errors)
        reasons.append(f"A/B 码错位 {text} mm（要求各 ≤{DEPTH_LIMIT_MM:.2f} mm）")
    if not reasons and not pose.get("pass"):
        reasons.append("有效重叠点不足或点云误差无法计算")
    return reasons


def summarize_poses(poses):
    latest = poses[-1] if poses else None
    selected = select_validated_poses(poses)
    pose_summaries = [
        {
            "index": index + 1,
            "id": p.get("id"),
            "pass": bool(p.get("pass")),
            "direction": _pose_direction_label(p.get("normal_v1")),
            "p95_mm": p.get("p95_mm"),
            "overlap_ratios": p.get("overlap_ratios"),
            "landmark_errors_mm": p.get("landmark_errors_mm"),
            "reasons": [] if p.get("pass") else _pose_failure_reasons(p),
        }
        for index, p in enumerate(poses)
    ]
    passed_directions = [item["direction"] for item in pose_summaries if item["pass"]]
    last_failure_reasons = [] if (not latest or latest.get("pass")) else _pose_failure_reasons(latest)
    return {
        "pass": bool(selected), "required_poses": REQUIRED_POSES,
        "validated_pose_count": len(selected), "passed_poses": sum(bool(p["pass"]) for p in poses),
        "attempts": len(poses), "accepted_pose_ids": [p["id"] for p in selected],
        "last_pose_pass": latest["pass"] if latest else None,
        "p95_mm": max(p["p95_mm"] for p in selected) if selected else latest["p95_mm"] if latest else None,
        "overlap_ratios": latest["overlap_ratios"] if latest else None,
        "landmark_errors_mm": latest["landmark_errors_mm"] if latest else None,
        "max_landmark_error_mm": max(max(p["landmark_errors_mm"]) for p in selected) if selected else None,
        "rois": latest["rois"] if latest else None,
        "pose_summaries": pose_summaries,
        "passed_directions": passed_directions,
        "last_failure_reasons": last_failure_reasons,
    }
