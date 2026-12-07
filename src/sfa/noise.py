"""深度噪声模型 σ_z(z, θ) 与重复性估计。

对应技术路线第 ①/⑦ 段，以及误差定义里的噪声与重复性口径。
实施草案》§3 Step 1：**平板 5 距离 × 3 角度共 15 组**，统计每组深度残差 RMS，
拟合 ``σ_z = a·z² + b``，再乘入射角修正项。

这一步做完，表 C 的 `depth_sigma_mm` 才有依据，否则只能填常数。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np


# ---------------------------------------------------------------- 模型


@dataclass
class NoiseModel:
    """经验噪声模型。

    ``sigma_z = (a·z² + b) · f(θ)``，z 单位 mm，σ 单位 mm。
    ``f(θ)`` 默认取 ``1/cos θ``（结构光在斜入射下的典型放大），
    也可改用实测曲线：给 ``theta_deg`` / ``factor`` 两个数组即按插值使用。
    """

    a: float = 3.0e-6
    b: float = 0.6
    theta_max_deg: float = 87.0
    incidence_mode: str = "sec"          # "sec" 或 "flat"
    lateral_sigma_mm: float = 0.4
    theta_deg: tuple[float, ...] = ()
    factor: tuple[float, ...] = ()
    meta: dict[str, Any] = field(default_factory=dict)

    def factor_incidence(self, incidence_deg: np.ndarray) -> np.ndarray:
        th = np.clip(np.asarray(incidence_deg, dtype=float), 0.0, self.theta_max_deg)
        if self.theta_deg and self.factor:
            return np.interp(th, np.asarray(self.theta_deg, float), np.asarray(self.factor, float))
        if self.incidence_mode == "flat":
            return np.ones_like(th)
        return 1.0 / np.cos(np.radians(th))

    def sigma_z(self, z_mm: np.ndarray, incidence_deg: np.ndarray | float = 0.0) -> np.ndarray:
        """深度方向 1σ（mm）。z 是**轴向深度**，不是光心距；负值返回 0。"""
        z = np.asarray(z_mm, dtype=float)
        sigma = self.a * z ** 2 + self.b
        sigma = np.where(np.isfinite(z) & (z > 0) & np.isfinite(sigma), sigma, 0.0)
        return np.maximum(sigma, 0.0) * self.factor_incidence(np.asarray(incidence_deg, dtype=float))

    def hole_probability(self, incidence_deg: np.ndarray, base: float = 0.002,
                         k: float = 0.30, theta0: float = 45.0) -> np.ndarray:
        """缺测概率：正入射附近很低，越过 theta0 后按平方增长。纯经验形式。"""
        th = np.asarray(incidence_deg, dtype=float)
        over = np.clip((th - theta0) / (90.0 - theta0), 0.0, 1.0)
        return np.clip(base + k * over ** 2, 0.0, 0.95)

    def to_dict(self) -> dict[str, Any]:
        return {
            "a": self.a, "b": self.b, "theta_max_deg": self.theta_max_deg,
            "incidence_mode": self.incidence_mode,
            "lateral_sigma_mm": self.lateral_sigma_mm,
            "theta_deg": list(self.theta_deg), "factor": list(self.factor),
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NoiseModel":
        known = set(cls.__dataclass_fields__)
        payload = {k: v for k, v in data.items() if k in known}
        for key in ("theta_deg", "factor"):
            if key in payload:
                payload[key] = tuple(payload[key])
        return cls(**payload)

    def formula(self) -> str:
        return f"sigma_z = ({self.a:.3e}·z² + {self.b:.3f}) · f(θ), f={self.incidence_mode}"


# ---------------------------------------------------------------- 拟合


def fit_sigma_model(distances_mm: Sequence[float], sigmas_mm: Sequence[float]) -> dict[str, Any]:
    """由 5 距离 × 3 角度实测的 σ 拟合 a、b，返回系数与拟合质量。

    这里假定调用方已按入射角归一化（或只用正入射那组），因为 a、b 描述的是
    距离项；入射项单独由 ``factor`` 承担。

    约束：距离必须为正、σ 必须非负有限、样本至少 2 组；拟合结果若在样本域内
    给出负 σ，会被截到 0，并在返回的 ``clipped`` 里标出，避免拿负噪声进预算
    （评审"中等问题"：`fit_sigma_model([400,500],[2,1])` 外推得到 −0.222 mm）。
    """
    z = np.asarray(distances_mm, dtype=float).reshape(-1)
    s = np.asarray(sigmas_mm, dtype=float).reshape(-1)
    if z.size != s.size:
        raise ValueError(f"距离与 σ 数量不一致：{z.size} vs {s.size}")
    if z.size < 2:
        raise ValueError("拟合噪声模型至少需要 2 组（建议 5 个距离）")
    if not np.all(np.isfinite(z)) or np.any(z <= 0):
        raise ValueError("距离必须是有限正值（mm）")
    if not np.all(np.isfinite(s)) or np.any(s < 0):
        raise ValueError("σ 必须是非负有限值（mm）")
    A = np.column_stack([z ** 2, np.ones_like(z)])
    coef, *_ = np.linalg.lstsq(A, s, rcond=None)
    pred = np.maximum(A @ coef, 0.0)
    resid = s - pred
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((s - s.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {
        "a": float(coef[0]), "b": float(coef[1]),
        "r2": r2,
        "rmse_mm": float(np.sqrt(ss_res / z.size)),
        "n": int(z.size),
        "clipped": bool(np.any(A @ coef < 0)),
        "distances_mm": z.tolist(),
        "sigmas_mm": s.tolist(),
        "predicted_mm": pred.tolist(),
    }


def normals_to_incidence(normals: np.ndarray, view_dirs: np.ndarray) -> np.ndarray:
    """局部法向与光轴夹角（度）。法向与视线无需预先同号。

    接受单个光轴 ``(3,)`` 或逐行光轴 ``(N,3)``；零向量与非有限方向返回 NaN，
    不返回 90°（那会被当成人射角很大，污染分层）。
    """
    n = np.atleast_2d(np.asarray(normals, dtype=float))
    d = np.asarray(view_dirs, dtype=float)
    if d.ndim == 1:
        d = d.reshape(1, 3)
        d = np.repeat(d, len(n), axis=0) if len(n) > 1 else d
    if d.shape[0] != n.shape[0]:
        raise ValueError(f"法向 {n.shape} 与方向 {d.shape} 行数不一致")
    nn = np.linalg.norm(n, axis=1, keepdims=True)
    dn = np.linalg.norm(d, axis=1, keepdims=True)
    bad = (nn[:, 0] < 1e-12) | (dn[:, 0] < 1e-12) | ~np.all(np.isfinite(n), axis=1) \
        | ~np.all(np.isfinite(d), axis=1)
    cos = np.clip(np.abs(np.sum(n * d, axis=1)) / np.maximum(nn[:, 0] * dn[:, 0], 1e-12), 0.0, 1.0)
    out = np.degrees(np.arccos(cos))
    out[bad] = np.nan
    return out


# ---------------------------------------------------------------- 重复性


def repeat_sigma(frames: Iterable[np.ndarray], *, robust: bool = True,
                 min_frames: int = 2) -> np.ndarray:
    """同一摆位重复采集的逐像素 1σ。

    口径（评审 S09）：

    - 每像素至少 ``min_frames`` 次有效回波才给 σ，否则返回 NaN——
      只有一帧有效时报 0 会让重复性看起来完美。
    - 默认用 1.4826·MAD；若 MAD 恰为 0 但该像素确实跨过量化档（std>0），
      退回用样本标准差，并靠 NaN/非零区分"真的没动"与"估不出来"。
    - 全为同一值的像素给 NaN：在量化数据里无法区分"稳定"和"分辨力下限"。

    返回与帧同形状的 σ（mm），无效处为 NaN。
    """
    stack = np.stack([np.asarray(f, dtype=float) for f in frames], axis=0)
    if stack.shape[0] == 0:
        raise ValueError("至少需要 1 帧才能谈重复性")
    stack = np.where((stack > 0) & np.isfinite(stack), stack, np.nan)
    count = np.sum(np.isfinite(stack), axis=0)

    with np.errstate(invalid="ignore", all="ignore"):
        if robust:
            med = np.nanmedian(stack, axis=0)
            mad = np.nanmedian(np.abs(stack - med), axis=0)
            sigma = 1.4826 * mad
            std = np.nanstd(stack, axis=0, ddof=1)
            sigma = np.where(sigma > 0, sigma, np.where(std > 0, std, np.nan))
        else:
            sigma = np.nanstd(stack, axis=0, ddof=1)
    sigma = np.where(count >= max(2, min_frames), sigma, np.nan)
    return np.asarray(sigma, dtype=float)


def summarize_repeat(sigma_mm: np.ndarray, valid_mask: np.ndarray | None = None) -> dict[str, Any]:
    """把逐像素 σ 汇总成报告用的几个数（中位、RMS、P95）。"""
    s = np.asarray(sigma_mm, dtype=float)
    if valid_mask is not None:
        s = s[np.asarray(valid_mask, dtype=bool)]
    s = s[np.isfinite(s)]
    if s.size == 0:
        return {"n_px": 0}
    return {
        "n_px": int(s.size),
        "median_mm": float(np.median(s)),
        "rms_mm": float(np.sqrt(np.mean(s ** 2))),
        "p95_mm": float(np.percentile(s, 95)),
    }


def noise_table(distances_mm: Sequence[float], angles_deg: Sequence[float],
                sigma_frames: Sequence[np.ndarray], valid_frame: np.ndarray
                ) -> list[dict[str, Any]]:
    """把 15 组（5 距离 × 3 角度）重复采集整理成噪声对照表。

    ``sigma_frames`` 与 ``distances_mm`` / ``angles_deg`` 一一对应，
    每个元素是该条件下重复采集的逐像素 σ 图。三者长度不一致直接报错，
    不做静默截短（评审"中等问题"）。
    """
    z = list(distances_mm)
    th = list(angles_deg)
    fr = list(sigma_frames)
    if not (len(z) == len(th) == len(fr)):
        raise ValueError(
            f"距离/角度/σ 组数不一致：{len(z)} / {len(th)} / {len(fr)}；"
            "15 组标定必须是 5 距离 × 3 角度一一对应")
    rows: list[dict[str, Any]] = []
    for zi, thi, sig in zip(z, th, fr):
        s = summarize_repeat(np.asarray(sig, float), valid_frame)
        rows.append({"distance_mm": float(zi), "incidence_deg": float(thi), **s})
    return rows


def decompose_plate_noise(
    depth_stack_mm: np.ndarray,
    intr,
    *,
    T_cam_bench=None,
    ref=None,
    roi_mask: np.ndarray | None = None,
    min_depth_mm: float = 100.0,
    max_depth_mm: float = 10000.0,
    min_valid_frac: float = 0.5,
    avg_ns: Sequence[int] = (1, 2, 4, 8, 16, 30),
) -> dict[str, Any]:
    """将标准平板多帧深度栈拆分为「帧间随机抖动」与「空间系统残差」。

    原理：
    - 帧间随机抖动 σ_rand：同一像素在 N 帧间的时间散布，可经多帧平均按 1/√N 折减；
    - 空间系统残差 σ_sys：将 N 帧先做像素级时间平均（压低随机抖动）后，
      点云相对参考平面（外部已标定平面或最小二乘拟合平面）仍稳定存在的空间残差，
      多帧平均无法消除该分量。
    """
    from .camera import Transform, backproject
    from .surface import ReferenceSurface

    stack = np.asarray(depth_stack_mm, dtype=float)
    if stack.ndim != 3 or stack.shape[0] < 2:
        raise ValueError("decompose_plate_noise 需要 (N, H, W) 且 N >= 2 的深度帧栈")
    n_frames, h, w = stack.shape

    in_range = np.isfinite(stack) & (stack >= min_depth_mm) & (stack <= max_depth_mm)
    if roi_mask is not None:
        rm = np.asarray(roi_mask, dtype=bool)
        if rm.shape != (h, w):
            raise ValueError(f"roi_mask 形状 {rm.shape} 与帧 {(h, w)} 不一致")
        in_range = in_range & rm[None, :, :]

    count = in_range.sum(axis=0)
    min_cnt = max(2, int(np.ceil(n_frames * float(min_valid_frac))))
    valid_px = count >= min_cnt
    if int(valid_px.sum()) < 10:
        return {"n_frames": int(n_frames), "n_valid_px": int(valid_px.sum()),
                "note": "有效像素不足 10 个，无法拆分噪声"}

    clean = np.where(in_range, stack, np.nan)
    with np.errstate(all="ignore"):
        z_mean = np.nanmean(clean, axis=0)
        z_std_t = np.nanstd(clean, axis=0, ddof=1)
        z_med_t = np.nanmedian(clean, axis=0)
        z_mad_t = 1.4826 * np.nanmedian(np.abs(clean - z_med_t[None, :, :]), axis=0)

    rand_std_vals = z_std_t[valid_px & np.isfinite(z_std_t)]
    rand_mad_vals = z_mad_t[valid_px & np.isfinite(z_mad_t)]
    sigma_rand_rms = float(np.sqrt(np.mean(rand_std_vals ** 2))) if rand_std_vals.size else float("nan")
    sigma_rand_med = float(np.median(rand_std_vals)) if rand_std_vals.size else float("nan")
    sigma_rand_mad_med = float(np.median(rand_mad_vals)) if rand_mad_vals.size else float("nan")

    # 空间系统残差：多帧平均深度图反投影后相对参考平面的残差
    T = Transform.identity() if T_cam_bench is None else T_cam_bench
    pts_c, _, _ = backproject(np.where(valid_px, z_mean, 0.0), intr, valid_px)
    pts_b = T.apply(pts_c)
    ref_used = ReferenceSurface.fit(pts_b, label="平板多帧平均拟合平面") if ref is None else ref
    d_sys = ref_used.signed_distance(pts_b)
    d_sys_med = float(np.median(d_sys))
    d_sys_mad = 1.4826 * float(np.median(np.abs(d_sys - d_sys_med)))
    d_sys_rms = float(np.sqrt(np.mean(d_sys ** 2)))
    d_sys_centered_rms = float(np.sqrt(np.mean((d_sys - np.mean(d_sys)) ** 2)))
    d_sys_p95 = float(np.percentile(np.abs(d_sys), 95))

    # 扣除平均后的剩余随机方差项：σ_sys_debiased² = max(σ_avg_plane² - σ_rand²/N, 0)
    rand_residual_in_avg = sigma_rand_rms / np.sqrt(n_frames) if np.isfinite(sigma_rand_rms) else 0.0
    sigma_sys_debiased_rms = float(np.sqrt(max(d_sys_centered_rms ** 2 - rand_residual_in_avg ** 2, 0.0)))

    # 单帧总空间残差（取第 0 帧对照）
    v0 = in_range[0] & valid_px
    pts0_c, _, _ = backproject(np.where(v0, stack[0], 0.0), intr, v0)
    d0 = ref_used.signed_distance(T.apply(pts0_c)) if len(pts0_c) else np.zeros(0)
    single_frame_rms = float(np.sqrt(np.mean(d0 ** 2))) if d0.size else float("nan")

    # 多帧平均非重叠块折减曲线（仅用全 N 帧均有效的像素）
    always = in_range.all(axis=0)
    curve: list[dict[str, Any]] = []
    if int(always.sum()) >= 10:
        vals_all = stack[:, always]
        sig1_med = None
        for n in avg_ns:
            n_int = int(n)
            if n_int < 1:
                continue
            n_blocks = n_frames // n_int
            if n_blocks < 2:
                continue
            blk_mean = vals_all[: n_blocks * n_int].reshape(n_blocks, n_int, -1).mean(axis=1)
            blk_std = blk_mean.std(axis=0, ddof=1)
            med_s = float(np.median(blk_std))
            if n_int == 1:
                sig1_med = med_s
            theory = (sig1_med / np.sqrt(n_int)) if (sig1_med is not None and sig1_med > 0) else None
            curve.append({
                "N": n_int,
                "n_blocks": int(n_blocks),
                "sigma_median_mm": med_s,
                "sigma_p95_mm": float(np.percentile(blk_std, 95)),
                "theory_1_over_sqrtN_mm": theory,
                "actual_over_theory": (med_s / theory) if (theory is not None and theory > 0) else None,
            })

    return {
        "n_frames": int(n_frames),
        "n_valid_px": int(valid_px.sum()),
        "n_always_valid_px": int(always.sum()),
        "reference_mode": ref_used.mode,
        "z_median_mm": float(np.median(z_mean[valid_px])),
        "sigma_rand_single_median_mm": sigma_rand_med,
        "sigma_rand_single_rms_mm": sigma_rand_rms,
        "sigma_rand_single_mad_median_mm": sigma_rand_mad_med,
        "sigma_rand_avg_est_rms_mm": float(rand_residual_in_avg),
        "sigma_sys_spatial_rms_mm": d_sys_rms,
        "sigma_sys_spatial_centered_rms_mm": d_sys_centered_rms,
        "sigma_sys_spatial_debiased_rms_mm": sigma_sys_debiased_rms,
        "sigma_sys_spatial_mad_mm": d_sys_mad,
        "sigma_sys_spatial_p95_abs_mm": d_sys_p95,
        "sigma_sys_bias_mean_mm": float(np.mean(d_sys)),
        "single_frame_plane_rms_mm": single_frame_rms,
        "averaging_curve": curve,
        "note": "多帧平均只折减 sigma_rand，不折减 sigma_sys；fitted 基准会吸收整体倾斜与平移",
    }
