"""参考面、局部拟合、法向与逐点不确定度。

对应技术路线 ④⑤⑥⑦ 段：参考面确定 → 有符号距离 →
局部拟合 → 法向 → 逐点不确定度 → 缺测识别。

两条不确定度路线按规范都实现，互相校核（草案 §3 Step 3）：

- **bootstrap**：邻域有放回重采样 50 次，每次重拟合，统计法向散布；
- **PCA 一阶**：对邻域散布矩阵特征分解，用一阶扰动式给角度不确定度。

量级关系（规范给的，用来做设计判断）::

    σ_θ ≈ k · σ_fit / (r · √N)   [rad]

它说明两件事：扩大邻域半径比增加点数更有效（线性 vs 平方根）；
但 r 不能无限大，会引进曲率偏差——这就是半径三档要都跑一遍的原因。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from . import camera as cam_mod
from .camera import unit
from .neighbors import RadiusIndex


# ---------------------------------------------------------------- 局部拟合


@dataclass
class PatchFit:
    """一次局部曲面拟合的结果。

    ``basis`` / ``coef`` / ``origin`` 只有二次曲面拟合才填；保留它们是为了
    能在**查询位对应的切向坐标**上重新求曲面点与梯度，而不是把点投到过质心的
    平面——后者对曲面有系统性偏差（评审 S01）。
    """

    normal: np.ndarray        # 单位法向（未定向）
    centroid: np.ndarray      # 邻域质心
    rmse: float               # 拟合残差 RMS，mm
    planarity: float          # (λ2 − λ3) / λ1
    curvature: float          # 平均曲率估计，1/m（平面为 0）
    n_points: int
    eigenvalues: np.ndarray   # 升序 λ3 ≤ λ2 ≤ λ1
    fit_type: str = "plane"
    basis: np.ndarray | None = None    # 3×3，列依次为 (w, v, u) 轴
    coef: np.ndarray | None = None     # [a, b, c, d, e, f]，w = a u² + b uv + c v² + d u + e v + f
    origin: np.ndarray | None = None   # 局部基原点（邻域质心）

    def oriented(self, view_point: np.ndarray) -> np.ndarray:
        """把法向翻到朝向观察点的一侧（"朝外"）。"""
        d = np.asarray(view_point, float) - self.centroid
        return -self.normal if float(np.dot(self.normal, d)) < 0 else self.normal

    def point_and_normal(self, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """给定查询位，返回该位对应的曲面点与外法向（未定向）。

        平面：把查询位正交投影到拟合平面上。
        二次曲面：取查询位在同一局部 (u, v) 处的曲面高度与梯度，
        再变回世界系。这样点落在拟合出的曲面上，而不是它的切平面上。
        """
        q = np.asarray(query, float).reshape(3)
        if self.fit_type.startswith("plane") or self.basis is None or self.coef is None:
            d = float(np.dot(q - self.centroid, self.normal))
            p = q - d * self.normal
            return p, self.normal

        a, b, c, d, e, f = [float(v) for v in self.coef]
        loc = (q - self.origin) @ self.basis          # (w, v, u)
        u0, v0 = float(loc[2]), float(loc[1])
        w0 = a * u0 * u0 + b * u0 * v0 + c * v0 * v0 + d * u0 + e * v0 + f
        p = self.origin + self.basis @ np.array([w0, v0, u0])
        # 图面 w = f(u, v) 的法向，在 (w, v, u) 基里为 (−1, f_v, f_u)
        fu = 2 * a * u0 + b * v0 + d
        fv = b * u0 + 2 * c * v0 + e
        n_local = np.array([-1.0, fv, fu])
        n = self.basis @ (n_local / np.linalg.norm(n_local))
        return p, unit(n.reshape(1, 3))[0]


def plane_fit(pts: np.ndarray) -> PatchFit:
    """PCA 平面拟合。法向取最小特征向量。"""
    p = np.asarray(pts, dtype=float)
    n = len(p)
    if n < 3:
        raise ValueError(f"平面拟合至少需要 3 点，收到 {n}")
    c = p.mean(axis=0)
    q = p - c
    # 散布矩阵特征分解（eigh 返回升序）
    lam, vec = np.linalg.eigh(q.T @ q)
    normal = vec[:, 0]
    d = q @ normal
    rmse = float(np.sqrt(np.mean(d ** 2)))
    lam1 = float(lam[2]) if lam[2] > 0 else 1e-12
    planarity = float((lam[1] - lam[0]) / lam1) if lam1 > 0 else float("nan")
    return PatchFit(normal=unit(normal.reshape(1, 3))[0], centroid=c, rmse=rmse,
                    planarity=planarity, curvature=0.0, n_points=n,
                    eigenvalues=lam.copy(), fit_type="plane")


def quadric_fit(pts: np.ndarray) -> PatchFit:
    """二次曲面拟合：在 PCA 局部基里拟合 w = a u² + b uv + c v² + d u + e v + f。

    法向取原点处梯度，曲率取 (a + c) 换算成 1/m。点数不足 6 或设计矩阵秩不足时
    退回平面拟合（并把 ``fit_type`` 记成 ``quadric(fallback)``，不冒充二次曲面）。
    """
    p = np.asarray(pts, dtype=float)
    n = len(p)
    if n < 6:
        out = plane_fit(p)
        out.fit_type = "quadric(fallback)"
        return out
    c = p.mean(axis=0)
    q = p - c
    lam, vec = np.linalg.eigh(q.T @ q)
    basis = vec  # 列：v3(小), v2, v1
    local = q @ basis
    u, v, w = local[:, 2], local[:, 1], local[:, 0]  # 以最大特征方向为 u、次为 v、法向为 w
    A = np.column_stack([u * u, u * v, v * v, u, v, np.ones_like(u)])
    if np.linalg.matrix_rank(A) < 6:
        out = plane_fit(p)
        out.fit_type = "quadric(fallback)"
        return out
    coef, *_ = np.linalg.lstsq(A, w, rcond=None)
    a, b, cc, d, e, _f = coef
    resid = w - A @ coef
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    # 局部基里的法向：w 为第三轴（对应最小特征向量方向 = basis[:,0]）
    g = np.array([-d, -e, 1.0])
    n_local = g / np.linalg.norm(g)
    # local 坐标轴顺序是 (w, v, u) 对应 basis 的 (0,1,2) 列
    normal = basis @ np.array([n_local[2], n_local[1], n_local[0]])
    lam1 = float(lam[2]) if lam[2] > 0 else 1e-12
    planarity = float((lam[1] - lam[0]) / lam1) if lam1 > 0 else float("nan")
    # 平均曲率量级：H ≈ (a + c)，单位 1/mm → 1/m
    curvature = float((a + cc) * 1000.0)
    return PatchFit(normal=unit(normal.reshape(1, 3))[0], centroid=c, rmse=rmse,
                    planarity=planarity, curvature=curvature, n_points=n,
                    eigenvalues=lam.copy(), fit_type="quadric",
                    basis=basis.copy(), coef=coef.copy(), origin=c.copy())


def fit_patch(pts: np.ndarray, fit_type: str = "plane") -> PatchFit:
    if fit_type.startswith("plane"):
        return plane_fit(pts)
    if fit_type.startswith("quadric"):
        return quadric_fit(pts)
    raise ValueError(f"未知拟合类型 {fit_type!r}")


# ---------------------------------------------------------------- 不确定度


def angle_between_deg(a: np.ndarray, b: np.ndarray) -> float:
    """两向量夹角（度）。任一为零向量时返回 nan，不返回 90°（避免假的"垂直"）。"""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    cos = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos)))


def tangent_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """给单位法向构造切平面正交基 (e1, e2)。"""
    n = unit(np.asarray(normal, float).reshape(1, 3))[0]
    helper = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(n, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return e1, e2


#: 二维支撑的最小展宽（mm）：低于它认为邻域近似共线，法向不可定义。
MIN_SUPPORT_SPREAD_MM: float = 1.0
#: 次特征值与主特征值之比的下限：低于它判为共线。
MIN_EIGEN_RATIO: float = 0.01
#: bootstrap 成功重采样的最低比例（不达标记为未估计）。
MIN_BOOTSTRAP_SUCCESS: float = 0.80


def support_ok(fit: PatchFit, min_spread_mm: float = MIN_SUPPORT_SPREAD_MM) -> bool:
    """邻域二维支撑是否足以定义法向（评审 S02）。

    判据三条：点数够、主特征值对应展宽 ≥ 1 mm、次/主特征值比 ≥ 1%——
    任何一条不满足都会让 PCA 法向落在数值噪声上，而此时 RMS 往往"很好看"。
    """
    lam = np.asarray(fit.eigenvalues, float)
    if fit.n_points < 3 or not np.all(np.isfinite(lam)):
        return False
    lam1 = float(lam[2])
    lam2 = float(lam[1])
    if lam1 <= 0 or lam2 <= 0:
        return False
    if lam2 / lam1 < MIN_EIGEN_RATIO:
        return False
    spread = float(np.sqrt(lam1 / max(fit.n_points, 1)))
    return spread >= min_spread_mm


def patch_residual(fit: PatchFit, pts: np.ndarray) -> np.ndarray:
    """点到拟合曲面的近似正交距离（mm），用于离群剔除。

    平面：到平面的正交距离。
    二次曲面：纵向残差除以 sqrt(1 + f_u² + f_v²)，即一阶斜率的正交化近似。
    """
    p = np.atleast_2d(np.asarray(pts, float))
    if fit.fit_type.startswith("plane") or fit.basis is None or fit.coef is None:
        return np.abs((p - fit.centroid) @ fit.normal)
    a, b, c, d, e, f = [float(v) for v in fit.coef]
    loc = (p - fit.origin) @ fit.basis
    u, v, w = loc[:, 2], loc[:, 1], loc[:, 0]
    w_hat = a * u * u + b * u * v + c * v * v + d * u + e * v + f
    fu = 2 * a * u + b * v + d
    fv = b * u + 2 * c * v + e
    return np.abs(w - w_hat) / np.sqrt(1.0 + fu ** 2 + fv ** 2)


def bootstrap_sigma_deg(pts: np.ndarray, n_boot: int, rng: np.random.Generator,
                        fit_type: str = "plane", *, stats: dict | None = None
                        ) -> tuple[float, float]:
    """邻域重采样的法向方向不确定度（1σ，度）。

    口径（评审 S03）：把每次重采样的法向投影到基准法向的切平面，取两个有符号
    分量的协方差迹的平方根 ``sqrt(var(t1) + var(t2))``。这才是"法向方向散布"，
    与 PCA 一阶式的迹口径一致；直接取非负角距的**标准差**会系统性地小一半左右
    （对称散布时角距本身几乎不变）。

    返回 ``(sigma_deg, rms_deg)``；``stats`` 可选，回填成功次数与成功率。
    成功率不足 80% 或基准邻域退化时返回 ``(nan, nan)``——不估计，不猜。
    """
    p = np.asarray(pts, float)
    n = len(p)
    if n < 3 or n_boot < 3:
        return float("nan"), float("nan")
    try:
        base = fit_patch(p, fit_type)
    except (ValueError, np.linalg.LinAlgError):
        return float("nan"), float("nan")
    if not support_ok(base):
        return float("nan"), float("nan")

    e1, e2 = tangent_basis(base.normal)
    t1: list[float] = []
    t2: list[float] = []
    ang: list[float] = []
    n_fail = 0
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        sub = p[idx]
        try:
            fit = fit_patch(sub, fit_type)
        except (ValueError, np.linalg.LinAlgError):
            n_fail += 1
            continue
        if not support_ok(fit):
            n_fail += 1
            continue
        nv = fit.normal
        if float(np.dot(nv, base.normal)) < 0:
            nv = -nv
        t1.append(float(np.dot(nv, e1)))
        t2.append(float(np.dot(nv, e2)))
        ang.append(angle_between_deg(nv, base.normal))

    n_ok = len(t1)
    if stats is not None:
        stats.update({"n_boot": int(n_boot), "n_ok": int(n_ok), "n_fail": int(n_fail),
                      "success_ratio": float(n_ok / n_boot) if n_boot else 0.0})
    if n_ok < max(3, int(MIN_BOOTSTRAP_SUCCESS * n_boot)):
        return float("nan"), float("nan")

    var = float(np.var(t1, ddof=1) + np.var(t2, ddof=1))
    sigma = float(np.degrees(np.sqrt(max(var, 0.0))))
    rms = float(np.degrees(np.sqrt(np.mean(np.asarray(ang) ** 2))))
    return sigma, rms


def pca_first_order_sigma_deg(pts: np.ndarray) -> float:
    """PCA 一阶扰动式：σ_θ² = σ_fit² · Σ_{i=1,2} λ_i / (λ3 − λ_i)²。

    推导：法向为最小特征向量 v3，散布矩阵受残差扰动后
    E|δv3|² = σ² Σ λ_i/(λ3−λ_i)²（i 取另两个方向）。
    结果与规范的量级式 σ_θ ≈ k·σ_fit/(r√N) 同阶（k ≈ √2）。
    """
    p = np.atleast_2d(np.asarray(pts, float))
    n = len(p)
    if n < 3:
        return float("nan")
    q = p - p.mean(axis=0)
    lam, _vec = np.linalg.eigh(q.T @ q)          # 升序：λ3 ≤ λ2 ≤ λ1
    lam3, lam2, lam1 = lam[0], lam[1], lam[2]
    if lam1 <= 0 or lam2 <= 0 or lam2 / lam1 < MIN_EIGEN_RATIO:
        # 共线或退化：一阶式的分母会趋于零，给出无意义的巨值；此处判为不可估计
        return float("nan")
    sigma2 = lam3 / max(n - 1, 1)
    var = 0.0
    for lam_i in (lam1, lam2):
        denom = lam3 - lam_i
        if abs(denom) < 1e-18:
            return float("nan")
        var += sigma2 * lam_i / denom ** 2
    if not np.isfinite(var) or var < 0:
        return float("nan")
    return float(np.degrees(np.sqrt(var)))


# ---------------------------------------------------------------- 参考面


@dataclass
class ReferenceSurface:
    """测量系里的参考面（平面）。偏差、网格坐标、覆盖率分母都由它定义。"""

    normal: np.ndarray          # 单位法向（指向"外"）
    center: np.ndarray
    mode: str = "calibrated"    # calibrated / fitted
    label: str = ""
    rmse_mm: float = float("nan")
    n_points: int = 0

    def __post_init__(self) -> None:
        n = unit(np.asarray(self.normal, float).reshape(1, 3))[0]
        self.normal = n
        self.center = np.asarray(self.center, float).reshape(3)
        helper = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(n, helper)
        self.u_axis = u / np.linalg.norm(u)
        self.v_axis = np.cross(n, self.u_axis)

    def signed_distance(self, pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, float))
        return (p - self.center) @ self.normal

    def to_uv(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = np.atleast_2d(np.asarray(pts, float)) - self.center
        return p @ self.u_axis, p @ self.v_axis

    def from_uv(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        u = np.atleast_1d(np.asarray(u, float))
        v = np.atleast_1d(np.asarray(v, float))
        return (self.center.reshape(1, 3) + u.reshape(-1, 1) * self.u_axis
                + v.reshape(-1, 1) * self.v_axis)

    @classmethod
    def fit(cls, pts: np.ndarray, label: str = "最小二乘拟合平面") -> "ReferenceSurface":
        """由同批测量点拟合参考面。

        **模式固定为 fitted，不提供改成 calibrated 的入口**（评审 S11）：
        拟合面会把整体倾斜与弯曲吸收进参考，若被标成"已标定"，
        偏差就会被当成"相对于理想平面"，报告结论失真。
        """
        fit = plane_fit(pts)
        n = fit.normal
        if n[2] < 0:
            n = -n
        return cls(normal=n, center=fit.centroid, mode="fitted", label=label,
                   rmse_mm=fit.rmse, n_points=fit.n_points)

    @classmethod
    def calibrated(cls, normal: Sequence[float], center: Sequence[float],
                   label: str = "已标定理想平面") -> "ReferenceSurface":
        return cls(normal=np.asarray(normal, float), center=np.asarray(center, float),
                   mode="calibrated", label=label)

    def describe(self) -> dict[str, Any]:
        return {
            "mode": self.mode, "label": self.label,
            "normal": self.normal.tolist(), "center_mm": self.center.tolist(),
            "fit_rmse_mm": self.rmse_mm, "n_points": self.n_points,
            "note": ("偏差相对于已标定理想平面" if self.mode == "calibrated"
                     else "偏差相对于拟合平面，报告中不得写成绝对平整度"),
        }


# ---------------------------------------------------------------- 网格重采样


@dataclass
class GridMap:
    """参考面内固定网格上的统计结果（偏差图 / 缺测图的底层数据）。"""

    u_edges: np.ndarray
    v_edges: np.ndarray
    value: np.ndarray        # (nu, nv) 中值偏差，缺测为 nan
    count: np.ndarray        # (nu, nv) 点数
    valid: np.ndarray        # (nu, nv) 是否成格
    cells: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def u_centers(self) -> np.ndarray:
        return 0.5 * (self.u_edges[:-1] + self.u_edges[1:])

    @property
    def v_centers(self) -> np.ndarray:
        return 0.5 * (self.v_edges[:-1] + self.v_edges[1:])

    @property
    def fill_ratio(self) -> float:
        return float(self.valid.mean()) if self.valid.size else 0.0

    def stats(self) -> dict[str, Any]:
        v = self.value[np.isfinite(self.value)]
        if v.size == 0:
            return {"n_cells": int(self.valid.size), "fill_ratio": self.fill_ratio}
        return {
            "n_cells": int(self.valid.size),
            "n_filled": int(np.isfinite(self.value).sum()),
            "fill_ratio": self.fill_ratio,
            "median_mm": float(np.median(v)),
            "mean_mm": float(np.mean(v)),
            "p95_abs_mm": float(np.percentile(np.abs(v), 95)),
            "min_mm": float(np.min(v)),
            "max_mm": float(np.max(v)),
        }


def grid_map(cloud: np.ndarray, ref: ReferenceSurface, step_mm: float,
             margin_mm: float = 0.0, u_range: tuple[float, float] | None = None,
             v_range: tuple[float, float] | None = None, reduce: str = "median") -> GridMap:
    """把点云压到参考面网格上，逐格取中值得到有符号偏差图。"""
    u, v = ref.to_uv(cloud)
    d = ref.signed_distance(cloud)
    if u_range is None:
        pad = margin_mm
        u_range = (float(u.min()) - pad, float(u.max()) + pad)
    if v_range is None:
        pad = margin_mm
        v_range = (float(v.min()) - pad, float(v.max()) + pad)
    # 网格必须与 roi_grid 的采样位一一对应：用 floor 而不是 ceil，
    # 否则会给评价区外补一格、把 ROI 外的点算进来（评审 S06）。
    nu = max(int(np.floor((u_range[1] - u_range[0]) / step_mm)), 1)
    nv = max(int(np.floor((v_range[1] - v_range[0]) / step_mm)), 1)
    u_edges = u_range[0] + step_mm * np.arange(nu + 1, dtype=float)
    v_edges = v_range[0] + step_mm * np.arange(nv + 1, dtype=float)

    iu = np.clip(np.digitize(u, u_edges) - 1, 0, nu - 1)
    iv = np.clip(np.digitize(v, v_edges) - 1, 0, nv - 1)
    inside = (u >= u_edges[0]) & (u < u_edges[-1]) & (v >= v_edges[0]) & (v < v_edges[-1])
    iu = np.where(inside, iu, -1)
    iv = np.where(inside, iv, -1)

    value = np.full((nu, nv), np.nan)
    count = np.zeros((nu, nv), dtype=int)
    flat = iu * nv + iv
    keep = flat >= 0
    order = np.argsort(flat[keep], kind="stable")
    flat_k = flat[keep][order]
    d_k = d[keep][order]
    uniq, start, cnt = np.unique(flat_k, return_index=True, return_counts=True)
    for cell, s, c in zip(uniq, start, cnt):
        vals = d_k[s:s + c]
        value.flat[cell] = float(np.median(vals)) if reduce == "median" else float(np.mean(vals))
        count.flat[cell] = int(c)
    return GridMap(u_edges=u_edges, v_edges=v_edges, value=value, count=count,
                   valid=np.isfinite(value))


# ---------------------------------------------------------------- 逐点属性


@dataclass
class PointAttributes:
    """逐点属性，字段名与表 C 对齐。"""

    point_id: np.ndarray
    p: np.ndarray                 # (M,3) 估计表面点，mm
    n: np.ndarray                 # (M,3) 单位外法向
    n_sigma_deg: np.ndarray       # bootstrap
    n_sigma_pca_deg: np.ndarray   # PCA 一阶（校核用）
    fit_rmse_mm: np.ndarray
    depth_sigma_mm: np.ndarray
    incidence_deg: np.ndarray
    radius_mm: np.ndarray
    n_neighbors: np.ndarray
    planarity: np.ndarray
    curvature: np.ndarray
    d_signed_mm: np.ndarray
    valid_flag: np.ndarray
    invalid_reason: np.ndarray
    fit_type: str = "plane"
    #: bootstrap 重采样的平均成功率；低于 MIN_BOOTSTRAP_SUCCESS 的点 n_sigma_deg 为 NaN
    bootstrap_success: float = float("nan")

    def __len__(self) -> int:
        return len(self.point_id)

    def summary(self) -> dict[str, Any]:
        v = self.valid_flag == 1
        out: dict[str, Any] = {
            "n_samples": int(len(self)),
            "n_valid": int(v.sum()),
            "valid_ratio": float(v.mean()) if len(self) else 0.0,
            "fit_type": self.fit_type,
        }
        if v.any():
            out.update({
                "n_sigma_deg_median": float(np.nanmedian(self.n_sigma_deg[v])),
                "n_sigma_pca_deg_median": float(np.nanmedian(self.n_sigma_pca_deg[v])),
                "fit_rmse_mm_median": float(np.nanmedian(self.fit_rmse_mm[v])),
                "incidence_deg_median": float(np.nanmedian(self.incidence_deg[v])),
                "d_signed_mm_p95_abs": _p95_abs(self.d_signed_mm[v]),
            })
            for reason in np.unique(self.invalid_reason[~v]):
                if reason:
                    out.setdefault("invalid_counts", {})[str(reason)] = int(
                        np.sum(self.invalid_reason[~v] == reason))
        return out


def _p95_abs(values: np.ndarray) -> float:
    """绝对值的 P95；全为 NaN（例如拟合参考面时 d_signed 按规范留空）返回 NaN。"""
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.percentile(np.abs(a), 95)) if a.size else float("nan")


def sample_points(points: np.ndarray, index: RadiusIndex, queries: np.ndarray,
                  *, radius_mm: float, cfg, rng: np.random.Generator,
                  ref: ReferenceSurface, cam_pos: np.ndarray | None = None,
                  cam_axis: np.ndarray | None = None,
                  depth_sigma_fn=None, point_sigma: np.ndarray | None = None,
                  centers: np.ndarray | None = None,
                  do_bootstrap: bool = True,
                  roi_uv: tuple[tuple[float, float], tuple[float, float]] | None = None,
                  boundary_margin_mm: float | None = None) -> PointAttributes:
    """在给定采样位上逐点建模：定位 → 局部拟合 → 法向 → 两路不确定度 → 有效性判定。

    三处口径（对应评审 S01/S02/S04）：

    1. **定位**：采样位 q 只是"评价区里的一个预定位置"，未必落在表面上。
       ``centers`` 给出从图像/射线定位到的实际表面点（由 pipeline 按像素对应给出）；
       没有时退回用 q 本身。邻域仍在**真实表面点**周围按半径取，这样凸起高于
       邻域半径时也能被量到，而不是因为"球心在表面下方"而漏掉。
    2. **曲面点**：估计点由 ``PatchFit.point_and_normal`` 在查询位对应的切向坐标上
       重新求值，二次曲面不会退化成切平面。
    3. **入射角**：按"局部法向与来源视角**光轴**"的协议角计算；没有光轴时留 NaN，
       不再用"参考面中心→光心"这种随参考面变化的替代方向。
    """
    qs = np.atleast_2d(np.asarray(queries, float))
    m = len(qs)
    centers_arr = qs if centers is None else np.atleast_2d(np.asarray(centers, float))
    if centers_arr.shape != qs.shape:
        raise ValueError(f"centers 形状 {centers_arr.shape} 与 queries {qs.shape} 不一致")

    p_out = np.full((m, 3), np.nan)
    n_out = np.full((m, 3), np.nan)
    n_sigma = np.full(m, np.nan)
    n_sigma_pca = np.full(m, np.nan)
    rmse = np.full(m, np.nan)
    depth_sigma = np.full(m, np.nan)
    inc = np.full(m, np.nan)
    nbr = np.zeros(m, dtype=int)
    planarity = np.full(m, np.nan)
    curvature = np.full(m, np.nan)
    valid = np.zeros(m, dtype=bool)
    reason = np.full(m, "", dtype=object)
    d_signed = np.full(m, np.nan)
    radius_arr = np.full(m, float(radius_mm))
    boot_stats: list[dict] = []

    # 只接受显式给定的光轴；不再从参考面中心推断（评审 S05）
    cam_axis = None if cam_axis is None else unit(np.asarray(cam_axis, float).reshape(1, 3))[0]
    cam_pos = None if cam_pos is None else np.asarray(cam_pos, float).reshape(3)

    margin = cfg.boundary_margin_mm if boundary_margin_mm is None else float(boundary_margin_mm)
    if roi_uv is not None:
        u_all, v_all = ref.to_uv(qs)
        u_lo, u_hi = roi_uv[0]
        v_lo, v_hi = roi_uv[1]
        near_edge = ((u_all - u_lo < margin) | (u_hi - u_all < margin)
                     | (v_all - v_lo < margin) | (v_hi - v_all < margin))
    else:
        near_edge = np.zeros(m, dtype=bool)

    for i, q in enumerate(qs):
        if near_edge[i]:
            reason[i] = "boundary"
            continue
        c = centers_arr[i]
        idx = index.query_one(c, radius_mm)
        nbr[i] = idx.size
        if idx.size < cfg.min_neighbors:
            reason[i] = "hole" if idx.size == 0 else "too_few"
            continue
        pts = points[idx]
        try:
            fit = fit_patch(pts, cfg.fit_type)
        except (ValueError, np.linalg.LinAlgError):
            reason[i] = "too_few"
            continue
        # 离群剔除一次：残差按同一几何量（正交距离）计
        if cfg.outlier_sigma and cfg.outlier_sigma > 0 and idx.size > 6:
            d = patch_residual(fit, pts)
            keep = d <= max(cfg.outlier_sigma * max(fit.rmse, 1e-6), 1e-6)
            if keep.sum() >= cfg.min_neighbors and keep.sum() < idx.size:
                idx = idx[keep]          # 同步保留下标：point_sigma 也要跟着更新
                pts = points[idx]
                try:
                    fit = fit_patch(pts, cfg.fit_type)
                except (ValueError, np.linalg.LinAlgError):
                    reason[i] = "too_few"
                    continue
        nbr[i] = len(pts)
        if fit.rmse > cfg.fit_rmse_max_mm:
            reason[i] = "fit_rmse_exceed"
            rmse[i] = fit.rmse
            continue
        if not support_ok(fit):
            # 点数够但支撑近似共线：法向落在数值噪声上，不能当有效观测
            reason[i] = "too_few"
            rmse[i] = fit.rmse
            continue
        max_off_ratio = getattr(cfg, "max_centroid_offset_ratio", None)
        if max_off_ratio is not None and max_off_ratio > 0:
            if float(np.linalg.norm(fit.centroid - c)) > float(max_off_ratio) * float(radius_mm):
                # 邻域点明显偏向一侧（常见于掠射缺测边界单侧捞点），不能当完整支撑
                reason[i] = "boundary"
                rmse[i] = fit.rmse
                continue

        p_est, n_fit = fit.point_and_normal(q)
        if cam_pos is not None:
            normal = fit.oriented(cam_pos)
            # 曲面情形按"点指向相机"重新定向，保证与位置估计同侧
            if float(np.dot(normal, cam_pos - p_est)) < 0:
                normal = -normal
        else:
            normal = n_fit
            if normal.dot(ref.normal) < 0:
                normal = -normal
        _ = n_fit

        p_out[i] = p_est
        n_out[i] = normal
        rmse[i] = fit.rmse
        planarity[i] = fit.planarity
        curvature[i] = fit.curvature
        # d_signed 只在有独立参考面时填（评审 S11）；拟合面口径不冒充参考值
        if ref.mode == "calibrated":
            d_signed[i] = float(ref.signed_distance(p_est.reshape(1, 3))[0])
        n_sigma_pca[i] = pca_first_order_sigma_deg(pts)
        if do_bootstrap:
            st: dict = {}
            n_sigma[i] = bootstrap_sigma_deg(pts, cfg.bootstrap_n, rng, cfg.fit_type,
                                             stats=st)[0]
            boot_stats.append(st)
        if cam_axis is not None:
            cos = abs(float(np.dot(normal, cam_axis)))
            inc[i] = float(np.degrees(np.arccos(min(max(cos, -1.0), 1.0))))
        if point_sigma is not None:
            # 融合点云自带逐点 σ（体素内逆方差合成），用**剔除后**的支持点取中位数
            sig_neigh = np.asarray(point_sigma, float)[idx]
            sig_neigh = sig_neigh[np.isfinite(sig_neigh)]
            depth_sigma[i] = float(np.median(sig_neigh)) if sig_neigh.size else np.nan
        elif depth_sigma_fn is not None and cam_pos is not None and cam_axis is not None:
            # 噪声模型的 z 是**轴向深度**，不是光心距（评审 S04）
            z_axial = float(np.dot(p_est - cam_pos, cam_axis))
            depth_sigma[i] = float(depth_sigma_fn(z_axial,
                                                  inc[i] if np.isfinite(inc[i]) else 0.0))

        # 表 C 的有效行要求 n_sigma_deg / incidence_deg / depth_sigma_mm 可交付。
        # 估不出来（bootstrap 成功率不足、缺光轴、缺噪声模型）就标无效并写明原因，
        # 不允许 valid=1 却把空值写进表 C（评审 S02/S10 的接口约定）。
        missing = []
        if do_bootstrap and not np.isfinite(n_sigma[i]):
            missing.append("n_sigma")
        if not np.isfinite(n_sigma_pca[i]):
            missing.append("n_sigma_pca")
        if not np.isfinite(inc[i]):
            missing.append("incidence")
        if not np.isfinite(depth_sigma[i]):
            missing.append("depth_sigma")
        if missing:
            p_out[i] = np.nan
            n_out[i] = np.nan
            d_signed[i] = np.nan
            reason[i] = "too_few"
            continue
        valid[i] = True

    attrs = PointAttributes(
        point_id=np.arange(m), p=p_out, n=n_out, n_sigma_deg=n_sigma,
        n_sigma_pca_deg=n_sigma_pca, fit_rmse_mm=rmse, depth_sigma_mm=depth_sigma,
        incidence_deg=inc, radius_mm=radius_arr, n_neighbors=nbr, planarity=planarity,
        curvature=curvature, d_signed_mm=d_signed, valid_flag=valid.astype(int),
        invalid_reason=reason, fit_type=cfg.fit_type,
    )
    if boot_stats:
        ok = [s.get("success_ratio", 0.0) for s in boot_stats]
        attrs.bootstrap_success = float(np.mean(ok)) if ok else float("nan")
    return attrs


def grid_map_from_samples(attrs: "PointAttributes", u: np.ndarray, v: np.ndarray,
                          u_range: tuple[float, float], v_range: tuple[float, float],
                          step_mm: float) -> GridMap:
    """用**采样位上的估计值**生成偏差图，与表 C、覆盖率同一口径。

    为什么不直接拿点云分格：单点成格的格子会把 1.3 mm 级的单点深度噪声原样画出来，
    看起来像"平板上有一堆孤立凹凸"，而那些格子其实只有一两个点。
    采样位的值是邻域拟合后的测量输出，缺测位留 NaN，分母与覆盖率一致。
    """
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    nu = max(int(np.floor((u_range[1] - u_range[0]) / step_mm)), 1)
    nv = max(int(np.floor((v_range[1] - v_range[0]) / step_mm)), 1)
    u_edges = u_range[0] + step_mm * np.arange(nu + 1, dtype=float)
    v_edges = v_range[0] + step_mm * np.arange(nv + 1, dtype=float)

    iu = np.clip(np.floor((u - u_edges[0]) / step_mm).astype(int), 0, nu - 1)
    iv = np.clip(np.floor((v - v_edges[0]) / step_mm).astype(int), 0, nv - 1)
    value = np.full((nu, nv), np.nan)
    count = np.zeros((nu, nv), dtype=int)
    valid = np.asarray(attrs.valid_flag, int) == 1
    d = np.asarray(attrs.d_signed_mm, float)
    for k in range(len(u)):
        if not valid[k] or not np.isfinite(d[k]):
            continue
        value[iu[k], iv[k]] = d[k]
        count[iu[k], iv[k]] += 1
    return GridMap(u_edges=u_edges, v_edges=v_edges, value=value, count=count,
                   valid=np.isfinite(value))


def roi_grid(ref: "ReferenceSurface", truth_pts: np.ndarray, step_mm: float,
             margin_mm: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """由参考件的**标称范围**确定评价区，返回固定采样位的查询点。

    分母必须预先固定：评价区取自 CAD 标称几何（真值网格的外接范围），
    不取自实测点云的范围。否则缺测区域会让评价区自己缩小，覆盖率虚高
    （规范 §8 第 6 条：无效点不能悄悄从分母里消失）。

    返回 ``(queries, u, v, roi)``，``roi`` 里带 u/v 边界，供出图与网格统计复用。
    """
    u, v = ref.to_uv(truth_pts)
    u_lo, u_hi = float(u.min()) + margin_mm, float(u.max()) - margin_mm
    v_lo, v_hi = float(v.min()) + margin_mm, float(v.max()) - margin_mm
    if u_hi <= u_lo or v_hi <= v_lo:
        raise ValueError("评价区为空：检查 margin_mm 与参考件尺寸")
    us = np.arange(u_lo + step_mm / 2, u_hi - 1e-9, step_mm)
    vs = np.arange(v_lo + step_mm / 2, v_hi - 1e-9, step_mm)
    if us.size == 0 or vs.size == 0:
        raise ValueError("步长大于评价区尺寸，无法生成网格")
    U, V = np.meshgrid(us, vs, indexing="ij")
    queries = ref.from_uv(U.reshape(-1), V.reshape(-1))
    roi = {"u_range": (u_lo, u_hi), "v_range": (v_lo, v_hi), "step_mm": step_mm,
           "n_u": int(us.size), "n_v": int(vs.size), "n_samples": int(us.size * vs.size)}
    return queries, U.reshape(-1), V.reshape(-1), roi
