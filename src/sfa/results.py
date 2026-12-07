"""一次采集的处理结果：pipeline 产出、metrics 与 figures 消费的交接结构。

这样切分是为了让"算"与"判"分开：pipeline 只负责从深度图走到采样位上的
估计量；指标、图、表都在这一层之上做，不改动估计口径。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from . import config as C
from .camera import unit
from .surface import GridMap, PointAttributes, ReferenceSurface


@dataclass
class ErrorSet:
    """估计点相对真值的误差分解（只含**有效估计且真值可用**的采样位）。

    ``mask`` 比 ``attrs.valid_flag`` 更严：真值法向为零或非有限时，
    该位的法向角不可定义，一并剔除（评审：零真值法向会被算成 90°）。
    """

    mask: np.ndarray          # (M,) bool，参与统计的采样位
    e_n_mm: np.ndarray        # 沿真值法向的有符号误差
    e_t_mm: np.ndarray        # 切向误差模长
    e_3d_mm: np.ndarray       # 三维位置误差模长
    angle_deg: np.ndarray     # 法向角误差

    def __len__(self) -> int:
        return int(self.mask.sum())

    def stats(self, percentiles: Sequence[float] = (50.0, 90.0, 95.0)) -> dict[str, Any]:
        if len(self) == 0:
            return {"n": 0}
        out: dict[str, Any] = {
            "n": int(len(self)),
            "e_n_median_mm": float(np.median(self.e_n_mm[self.mask])),
            "e_n_mean_mm": float(np.mean(self.e_n_mm[self.mask])),
            "e_n_rms_mm": float(np.sqrt(np.mean(self.e_n_mm[self.mask] ** 2))),
            "angle_median_deg": float(np.median(self.angle_deg[self.mask])),
            "angle_rms_deg": float(np.sqrt(np.mean(self.angle_deg[self.mask] ** 2))),
            "e_3d_median_mm": float(np.median(self.e_3d_mm[self.mask])),
        }
        for p in percentiles:
            key = f"p{p:g}"
            out[f"e_n_abs_{key}_mm"] = float(np.percentile(np.abs(self.e_n_mm[self.mask]), p))
            out[f"e_3d_{key}_mm"] = float(np.percentile(self.e_3d_mm[self.mask], p))
            out[f"angle_{key}_deg"] = float(np.percentile(self.angle_deg[self.mask], p))
        return out


@dataclass
class SampleResult:
    """一条采集（或一次融合）在固定采样位上的结果。"""

    acq_id: str
    object_id: str
    pose_id: int
    view_set: str
    attrs: PointAttributes
    query_u: np.ndarray
    query_v: np.ndarray
    truth_p: np.ndarray
    truth_n: np.ndarray
    ref: ReferenceSurface
    grid: GridMap | None = None
    cloud_valid_ratio: float = float("nan")
    cloud: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    # -- 基本属性 --
    @property
    def n_samples(self) -> int:
        return len(self.attrs)

    @property
    def valid_mask(self) -> np.ndarray:
        return np.asarray(self.attrs.valid_flag, dtype=int) == 1

    @property
    def key(self) -> tuple[str, str, int, str]:
        """完整标识：对象 + 采集 + 摆位 + 视角组合。"""
        return (self.object_id, self.acq_id, self.pose_id, self.view_set)

    @property
    def pair_key(self) -> tuple[str, int]:
        """配对对照用的键：**只含对象与摆位**（评审：key 含 view_set 时两边永不相等）。

        单/双视角本来就不同视角组合，配对必须按"同一对象、同一摆位"对齐；
        遮挡布置不同时应在 ``object_id`` 上区分（如 ``PLATE-A@OCC``）。
        """
        return (self.object_id, self.pose_id)

    def sampled_points(self) -> np.ndarray:
        """采样位上的估计表面点（有效位），mm。

        检出限与平板波动应在这批点上算：它们是**测量输出**（邻域拟合后的结果），
        不是逐像素原始点。用原始点会引入单点深度噪声，把检出限抬到与算法无关的量级。
        """
        p = np.asarray(self.attrs.p, dtype=float)
        return p[self.valid_mask]

    # -- 误差分解 --
    def errors(self) -> ErrorSet:
        mask = self.valid_mask.copy()
        n = self.n_samples
        e_n = np.full(n, np.nan)
        e_t = np.full(n, np.nan)
        e_3d = np.full(n, np.nan)
        ang = np.full(n, np.nan)
        if mask.any():
            p = self.attrs.p[mask]
            nt_raw = np.atleast_2d(self.truth_n[mask]).astype(float)
            nt_norm = np.linalg.norm(nt_raw, axis=1)
            # 真值法向为零/非有限时，该采样位的角度不可定义：剔除，不按 90° 记
            usable = np.isfinite(nt_norm) & (nt_norm > 1e-12) & np.all(np.isfinite(p), axis=1)
            idx = np.nonzero(mask)[0][usable]
            mask = np.zeros(n, dtype=bool)
            mask[idx] = True
            if idx.size:
                nt = nt_raw[usable] / nt_norm[usable, None]
                p = p[usable]
                e3 = p - self.truth_p[idx]
                e_n_m = np.sum(e3 * nt, axis=1)
                e_t_m = np.linalg.norm(e3 - e_n_m[:, None] * nt, axis=1)
                ne_raw = np.atleast_2d(self.attrs.n[idx]).astype(float)
                ne_norm = np.linalg.norm(ne_raw, axis=1)
                ok_n = np.isfinite(ne_norm) & (ne_norm > 1e-12)
                ne = np.divide(ne_raw, np.where(ok_n, ne_norm, 1.0)[:, None])
                cos = np.clip(np.sum(ne * nt, axis=1), -1.0, 1.0)
                e_n[idx] = e_n_m
                e_t[idx] = e_t_m
                e_3d[idx] = np.linalg.norm(e3, axis=1)
                ang[idx] = np.where(ok_n, np.degrees(np.arccos(cos)), np.nan)
        return ErrorSet(mask=mask, e_n_mm=e_n, e_t_mm=e_t, e_3d_mm=e_3d, angle_deg=ang)

    # -- 覆盖率与有效点比例 --
    def coverage(self) -> dict[str, Any]:
        mask = self.valid_mask
        n_total = int(mask.size)
        n_valid = int(mask.sum())
        reasons: dict[str, int] = {}
        for r in np.asarray(self.attrs.invalid_reason)[~mask]:
            if r:
                reasons[str(r)] = reasons.get(str(r), 0) + 1
        return {
            "n_samples": n_total,
            "n_valid": n_valid,
            "coverage": float(n_valid / n_total) if n_total else 0.0,
            "rejection_rate": float(1 - n_valid / n_total) if n_total else 0.0,
            "invalid_counts": reasons,
            "cloud_valid_ratio": self.cloud_valid_ratio,
            "grid_fill_ratio": (self.grid.fill_ratio if self.grid is not None else float("nan")),
        }

    # -- 落表 --
    def to_point_rows(self) -> pd.DataFrame:
        """生成表 C 行（位置按规范换算为米；缺测位的 p/n 保持 NA）。"""
        a = self.attrs
        m = self.n_samples
        p = np.asarray(a.p, dtype=float)
        n = np.asarray(a.n, dtype=float)
        path_id = self.meta.get("path_id", f"GRID{self.meta.get('step_mm', 10):g}")
        return pd.DataFrame({
            "acq_id": np.full(m, self.acq_id, dtype=object),
            "path_id": np.full(m, path_id, dtype=object),
            "point_id": np.asarray(a.point_id, dtype=int),
            "p_x": p[:, 0] / 1000.0,
            "p_y": p[:, 1] / 1000.0,
            "p_z": p[:, 2] / 1000.0,
            "n_x": n[:, 0],
            "n_y": n[:, 1],
            "n_z": n[:, 2],
            "n_sigma_deg": np.asarray(a.n_sigma_deg, dtype=float),
            "fit_rmse_mm": np.asarray(a.fit_rmse_mm, dtype=float),
            "depth_sigma_mm": np.asarray(a.depth_sigma_mm, dtype=float),
            "incidence_deg": np.asarray(a.incidence_deg, dtype=float),
            "fit_type": np.full(m, a.fit_type, dtype=object),
            "radius_mm": np.asarray(a.radius_mm, dtype=float),
            "n_neighbors": np.asarray(a.n_neighbors, dtype=int),
            "planarity": np.asarray(a.planarity, dtype=float),
            "curvature": np.asarray(a.curvature, dtype=float),
            "valid_flag": np.asarray(a.valid_flag, dtype=int),
            "invalid_reason": np.where(np.asarray(a.valid_flag) == 1, C.NA,
                                       np.asarray(a.invalid_reason, dtype=object)),
            "view_set": np.full(m, self.view_set, dtype=object),
            "d_signed_mm": np.asarray(a.d_signed_mm, dtype=float),
        })

    # -- 摘要 --
    def summary(self) -> dict[str, Any]:
        return {
            "acq_id": self.acq_id,
            "object_id": self.object_id,
            "pose_id": self.pose_id,
            "view_set": self.view_set,
            "n_samples": self.n_samples,
            "coverage": self.coverage(),
            "errors": self.errors().stats(self.meta.get("percentiles", (50.0, 90.0, 95.0))),
            "signal": self.attrs.summary(),
            "reference": self.ref.describe(),
            "grid": (self.grid.stats() if self.grid is not None else None),
            "meta": {k: v for k, v in self.meta.items() if k not in ("percentiles",)},
        }


def group_by_object(results: Sequence[SampleResult]) -> dict[str, list[SampleResult]]:
    out: dict[str, list[SampleResult]] = {}
    for r in results:
        out.setdefault(r.object_id, []).append(r)
    return out
