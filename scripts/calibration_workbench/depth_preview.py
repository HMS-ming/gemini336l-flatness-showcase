"""Record a standalone depth check and render both cameras on a shared scale."""

import json
import re
from functools import lru_cache
from math import ceil, floor
from pathlib import Path

import cv2
import numpy as np


ROLES = ("V1", "V2")
CHECK_ID = re.compile(r"\d{8}_\d{6}_\d{6}_[0-9a-f]{8}")
MISSING_BGR = (162, 148, 255)


def depth_frames(path):
    frames = np.load(path, allow_pickle=False, mmap_mode="r")
    if frames.ndim != 3 or not all(frames.shape) or not np.issubdtype(frames.dtype, np.floating):
        raise ValueError("原始深度文件的帧数、尺寸或格式无效。")
    return frames


def valid_depth(path, frames, region=np.s_[:, :, :]):
    frames = frames[region]
    valid = np.isfinite(frames) & (frames > 0)
    mask = path.with_name("valid_stack.npy")
    if mask.is_file():
        recorded = np.load(mask, allow_pickle=False, mmap_mode="r")
        valid &= recorded[region]
    return frames, valid


def representative_depth(path):
    frames, valid = valid_depth(path, depth_frames(path))
    stable = valid.sum(axis=0) > len(frames) // 2
    depth = np.zeros(frames.shape[1:], dtype=np.float32)
    if stable.any():
        depth[stable] = np.nanmedian(np.where(valid[:, stable], frames[:, stable], np.nan), axis=0)
    return depth, len(frames)


def render_depth_pair(paths):
    samples = [representative_depth(path) for path in paths]
    distances = np.concatenate([depth[depth > 0] for depth, _ in samples])
    limits = None
    if distances.size:
        low, high = (float(value) for value in np.percentile(distances, (1, 99)))
        if high - low < 1:
            low = max(0.0, (low + high) / 2 - .5)
            high = low + 1
        limits = [low, high]

    output = []
    for depth, count in samples:
        valid = depth > 0
        normalized = np.zeros(depth.shape, dtype=np.uint8)
        if limits and valid.any():
            lo, hi = limits
            normalized[valid] = np.clip((depth[valid] - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
        image = cv2.applyColorMap(normalized, cv2.COLORMAP_VIRIDIS)
        image[~valid] = MISSING_BGR
        ok, png = cv2.imencode(".png", image)
        if not ok:
            raise ValueError("生成深度预览图失败。")
        output.append((png.tobytes(), {"width": depth.shape[1], "height": depth.shape[0],
                                       "frames": count, "valid_fraction": float(valid.mean())}))
    return limits, output


@lru_cache(maxsize=4)
def _cached_depth_pair(paths, file_versions):
    return render_depth_pair(paths)


def render_saved_depth(paths):
    files = [file for path in paths for file in (path, path.with_name("valid_stack.npy")) if file.is_file()]
    versions = tuple((file, file.stat().st_mtime_ns) for file in files)
    return _cached_depth_pair(paths, versions)


def roi_validity(path, box):
    if (not isinstance(box, list) or len(box) != 4
            or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in box)
            or box[0] >= box[2] or box[1] >= box[3]):
        raise ValueError("请在深度图上拖出有效的矩形选区。")
    frames = depth_frames(path)
    _, height, width = frames.shape
    x1, y1, x2, y2 = box
    _, valid = valid_depth(path, frames, np.s_[:, floor(y1*height):ceil(y2*height), floor(x1*width):ceil(x2*width)])
    stable = valid.sum(axis=0) > len(frames) // 2
    return {"valid": int(stable.sum()), "total": int(stable.size)}
