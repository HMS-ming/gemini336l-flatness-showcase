"""半径邻域检索与体素下采样。

为什么不用 k 近邻：点密度随相机距离与摆位变化，固定点数 k 在不同摆位间
不可比——同样的 k 在近处对应 3 mm 半径、远处可能是 15 mm。规范要求
**按半径取邻域并记录实际点数**（草案 §5 取舍一）。

这里没有 scipy，用"按 x 排序 + 二分裁剪"的暴力检索实现。评价点数量
（10 mm 网格、几百到几千个）下足够快；全点云请先降采样。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class RadiusIndex:
    """三维点集的半径检索。构建 O(N log N)，单次查询 O(log N + 候选数)。"""

    def __init__(self, points: np.ndarray):
        pts = np.asarray(points, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"points 必须是 (N, 3)，收到 {pts.shape}")
        self.points = pts
        self._order = np.argsort(pts[:, 0], kind="stable")
        self._xs = pts[self._order, 0]

    def __len__(self) -> int:
        return len(self.points)

    def query_one(self, q: np.ndarray, r: float, *, exclude_self: int | None = None) -> np.ndarray:
        """返回距 q 不超过 r 的点下标（升序）。

        ``r`` 必须为**有限非负数**：``r < 0``、``NaN``、``inf`` 均报中文
        ``ValueError``。``r == 0`` 合法，返回与 q 完全重合的点（距离平方
        不超过 0，即逐坐标相等）；点集为空时返回空下标数组。
        """
        r = float(r)
        if not np.isfinite(r) or r < 0.0:
            raise ValueError(f"半径 r 必须为有限非负数，收到 {r}")
        q = np.asarray(q, dtype=float).reshape(3)
        lo = np.searchsorted(self._xs, q[0] - r, side="left")
        hi = np.searchsorted(self._xs, q[0] + r, side="right")
        if hi <= lo:
            return np.empty(0, dtype=np.int64)
        cand = self._order[lo:hi]
        diff = self.points[cand] - q
        d2 = np.einsum("ij,ij->i", diff, diff)
        keep = d2 <= r * r
        idx = cand[keep]
        if exclude_self is not None:
            idx = idx[idx != exclude_self]
        return np.sort(idx)

    def query(self, queries: np.ndarray, r: float) -> list[np.ndarray]:
        """批量查询。返回与 queries 等长的下标数组列表。

        ``queries`` 为空列表或 ``(0, 3)`` 空数组时返回 ``[]``，不把空数组
        误当成一个 ``(1, 0)`` 的查询再报形状错误。
        """
        r = float(r)
        if not np.isfinite(r) or r < 0.0:
            raise ValueError(f"半径 r 必须为有限非负数，收到 {r}")
        qs = np.asarray(queries, dtype=float)
        if qs.size == 0:
            return []
        qs = np.atleast_2d(qs)
        if qs.ndim != 2 or qs.shape[1] != 3:
            raise ValueError(f"queries 必须是 (M, 3)，收到 {qs.shape}")
        return [self.query_one(q, r) for q in qs]

    def nearest(self, q: np.ndarray, search_r: float) -> tuple[int, float]:
        """在 search_r 内找最近点；找不到返回 (-1, inf)。"""
        idx = self.query_one(q, search_r)
        if idx.size == 0:
            return -1, float("inf")
        d = np.linalg.norm(self.points[idx] - np.asarray(q, float).reshape(3), axis=1)
        j = int(np.argmin(d))
        return int(idx[j]), float(d[j])


def voxel_downsample(points: np.ndarray, voxel_mm: float, weights: np.ndarray | None = None
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """体素下采样：每个体素取加权均值点。

    返回 (centers, counts, indices)，``indices`` 是每个体素的代表性原始下标
    （取距均值最近的点，便于回查来源）。

    空点云返回三个空数组（``centers`` 为 ``(0, 3)``），用于整帧缺测；
    ``voxel_mm`` 非有限或非正、``weights`` 长度与点数不一致时报中文
    ``ValueError``。
    """
    pts = np.asarray(points, dtype=float)
    voxel_mm = float(voxel_mm)
    if not np.isfinite(voxel_mm) or voxel_mm <= 0:
        raise ValueError(f"voxel_mm 必须为有限正数，收到 {voxel_mm}")
    w = np.ones(len(pts)) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (len(pts),):
        raise ValueError(
            f"weights 长度必须与点数一致：点数 {len(pts)}，weights 形状 {w.shape}")
    if pts.size == 0:
        # 整帧缺测（全遮挡、全反光）会给出空点云，下游应拿到空结果而不是异常
        return (np.zeros((0, 3)), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
    keys = np.floor(pts / voxel_mm).astype(np.int64)
    # 把三维体素键压成一维，避免 3 列 lexsort 的额外开销
    k = keys - keys.min(axis=0)
    span = k.max(axis=0) + 1
    flat = (k[:, 0] * span[1] + k[:, 1]) * span[2] + k[:, 2]
    order = np.argsort(flat, kind="stable")
    flat_sorted = flat[order]
    uniq, start, counts = np.unique(flat_sorted, return_index=True, return_counts=True)

    centers = np.empty((len(uniq), 3))
    indices = np.empty(len(uniq), dtype=np.int64)
    for i, (s, c) in enumerate(zip(start, counts)):
        sel = order[s:s + c]
        ww = w[sel]
        tot = ww.sum()
        if tot <= 0:
            ctr = pts[sel].mean(axis=0)
        else:
            ctr = (pts[sel] * ww[:, None]).sum(axis=0) / tot
        centers[i] = ctr
        d = np.linalg.norm(pts[sel] - ctr, axis=1)
        indices[i] = int(sel[int(np.argmin(d))])
    return centers, counts.astype(np.int64), indices


def grid_in_plane(center: np.ndarray, normal: np.ndarray, half_u: float, half_v: float,
                  step: float, margin: float = 0.0) -> np.ndarray:
    """在一个平面上生成规则采样网格（固定网格口径，覆盖率分母由它决定）。

    平面由中心与法向给出，网格铺在平面内；返回 (M, 3) 的测量系坐标。

    ``step`` 必须为有限正数；``step <= 0``、``NaN`` / ``inf``，或
    ``margin`` 过大导致任一方向无采样点时，报中文 ``ValueError``，
    而不是返回空数组让下游在 ``min()`` / 覆盖率分母处崩溃。
    """
    step = float(step)
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError(f"step 必须为有限正数，收到 {step}")
    margin = float(margin)
    if not np.isfinite(margin) or margin < 0.0:
        raise ValueError(f"margin 必须为有限非负数，收到 {margin}")
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    helper = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u_axis = np.cross(n, helper)
    u_axis /= np.linalg.norm(u_axis)
    v_axis = np.cross(n, u_axis)
    us = np.arange(-half_u + margin, half_u - margin + 1e-9, step)
    vs = np.arange(-half_v + margin, half_v - margin + 1e-9, step)
    if us.size == 0 or vs.size == 0:
        raise ValueError(
            "网格为空：检查 step 与 margin（margin 不能接近或超过 half_u / half_v）")
    U, V = np.meshgrid(us, vs, indexing="ij")
    pts = (np.asarray(center, float).reshape(1, 3)
           + U.reshape(-1, 1) * u_axis.reshape(1, 3)
           + V.reshape(-1, 1) * v_axis.reshape(1, 3))
    return pts
