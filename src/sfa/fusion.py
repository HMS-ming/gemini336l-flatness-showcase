"""双视角融合与重叠区对齐检查。

配对对照要回答的问题是：同一评价区、同一采样网格、同一拟合方法下，
加入补充视角（V2）后，缺测和误差怎么变。为此需要三件事：

1. **逐点权重**：按该点的深度噪声 1/σ² 加权。σ 由噪声模型给出，
   入射角用深度图的局部梯度粗算——这不需要先有精拟合，只用于加权。
2. **融合**：体素内按逆方差加权平均，融合后 σ = √(1/Σw)。
   规范明确禁止简单平均（会让差视角拖累好视角）。
3. **重叠区对齐检查**：两视角点云在共同可见区做最近邻距离统计。
   若重叠区出现明显双层或错位，先回查外参与深度尺度，而不是直接融合。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .camera import Intrinsics, Transform, unit
from .neighbors import RadiusIndex, voxel_downsample
from .noise import NoiseModel


# ---------------------------------------------------------------- 粗法向


def coarse_normals_from_depth(depth_mm: np.ndarray, intr: Intrinsics,
                              valid: np.ndarray | None = None
                              ) -> tuple[np.ndarray, np.ndarray]:
    """用深度图梯度粗估相机系法向与入射角。

    只是给融合加权用的粗估计，不进入表 C，也不作为成果。
    切空间：``du = (z/fx, 0, ∂z/∂u)``、``dv = (0, z/fy, ∂z/∂v)``，法向为叉积。
    """
    d = np.asarray(depth_mm, dtype=float)
    vmask = np.isfinite(d) & (d > 0) if valid is None else np.asarray(valid, bool) & (d > 0)
    # 无效像素用有效深度的中位数填充，只为让梯度可算；无效像素本身不参与加权
    if vmask.any():
        fill_value = float(np.median(d[vmask]))
    else:
        shape = d.shape
        return np.zeros((*shape, 3)), np.full(shape, np.nan)
    filled = np.where(vmask & np.isfinite(d), d, fill_value)
    dzdu = np.gradient(filled, axis=1)
    dzdv = np.gradient(filled, axis=0)
    z = filled
    du = np.stack([z / intr.fx, np.zeros_like(z), dzdu], axis=-1)
    dv = np.stack([np.zeros_like(z), z / intr.fy, dzdv], axis=-1)
    n = np.cross(du, dv)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    n = np.divide(n, np.where(norm < 1e-12, 1.0, norm))
    # 朝外：指向相机（相机在原点，视线为 +z），故法向 z 分量应为负
    flip = n[..., 2] > 0
    n[flip] *= -1.0
    cos = np.clip(-n[..., 2], 0.0, 1.0)  # 与光轴夹角余弦
    incidence = np.degrees(np.arccos(cos))
    return n, incidence


def point_weights(depth_mm: np.ndarray, intr: Intrinsics, noise: NoiseModel,
                  valid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """逐有效像素的融合权重 ``w = 1/σ_z²``。返回 (w, sigma, incidence)。"""
    d = np.asarray(depth_mm, float)
    vmask = np.isfinite(d) & (d > 0) if valid is None else np.asarray(valid, bool) & (d > 0)
    _n, inc = coarse_normals_from_depth(d, intr, vmask)
    sigma = noise.sigma_z(np.where(vmask, d, 0.0), np.where(vmask, inc, 0.0))
    sigma = np.where(vmask & np.isfinite(sigma) & (sigma > 1e-6), sigma, np.nan)
    w = 1.0 / np.where(np.isfinite(sigma), sigma, np.nan) ** 2
    return w[vmask], sigma[vmask], inc[vmask]


# ---------------------------------------------------------------- 融合


@dataclass
class FusedCloud:
    """融合后的点云。附带逐点 σ、体素内来源计数，供后续采样与解释。"""

    points: np.ndarray
    sigma_mm: np.ndarray
    counts: np.ndarray
    n_source_points: int = 0
    sources: dict[str, int] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.points)

    def summary(self) -> dict[str, Any]:
        return {
            "n_fused_points": int(len(self.points)),
            "n_source_points": int(self.n_source_points),
            "sigma_mm_median": float(np.nanmedian(self.sigma_mm)) if len(self) else float("nan"),
            "sigma_mm_p95": float(np.nanpercentile(self.sigma_mm, 95)) if len(self) else float("nan"),
            "counts_median": float(np.median(self.counts)) if len(self) else 0.0,
            "sources": dict(self.sources),
        }


def fuse_clouds(clouds: Sequence[np.ndarray], sigmas: Sequence[np.ndarray],
                voxel_mm: float, labels: Sequence[str] | None = None) -> FusedCloud:
    """体素内逆方差加权融合。

    参数
    ----
    clouds : 若干 (N_i, 3) 点云，已在同一坐标系（台架系）。
    sigmas : 与 clouds 一一对应的逐点 σ（mm），用于算权重 1/σ²。
    voxel_mm : 体素边长；同一体素内的点合成一个代表点。
    """
    if len(clouds) != len(sigmas):
        raise ValueError("clouds 与 sigmas 数量不一致")
    pts_list = [np.asarray(c, float) for c in clouds]
    sig_list = [np.asarray(s, float).reshape(-1) for s in sigmas]
    for i, (c, s) in enumerate(zip(pts_list, sig_list)):
        if len(c) != len(s):
            raise ValueError(f"第 {i} 个点云与 σ 长度不一致：{len(c)} vs {len(s)}")

    labels = list(labels or [f"src{i}" for i in range(len(pts_list))])
    pts = np.concatenate(pts_list, axis=0)
    sig = np.concatenate(sig_list, axis=0)
    src_idx = np.concatenate([np.full(len(c), i) for i, c in enumerate(pts_list)])
    good = np.isfinite(sig) & (sig > 1e-6)
    pts, sig, src_idx = pts[good], sig[good], src_idx[good]
    if len(pts) == 0:
        return FusedCloud(points=np.zeros((0, 3)), sigma_mm=np.zeros(0),
                          counts=np.zeros(0, dtype=int), n_source_points=0)

    w = 1.0 / sig ** 2
    keys = np.floor(pts / voxel_mm).astype(np.int64)
    k0 = keys - keys.min(axis=0)
    span = k0.max(axis=0) + 1
    flat = (k0[:, 0] * span[1] + k0[:, 1]) * span[2] + k0[:, 2]
    uniq, inv = np.unique(flat, return_inverse=True)

    wsum = np.bincount(inv, weights=w, minlength=len(uniq))
    centers = np.column_stack([
        np.bincount(inv, weights=w * pts[:, 0], minlength=len(uniq)) / wsum,
        np.bincount(inv, weights=w * pts[:, 1], minlength=len(uniq)) / wsum,
        np.bincount(inv, weights=w * pts[:, 2], minlength=len(uniq)) / wsum,
    ])
    sigma_fused = np.sqrt(1.0 / wsum)
    counts = np.bincount(inv, minlength=len(uniq)).astype(int)

    sources = {labels[i]: int(np.sum(src_idx == i)) for i in range(len(labels))}
    return FusedCloud(points=centers, sigma_mm=sigma_fused, counts=counts,
                      n_source_points=int(len(pts)), sources=sources)


# ---------------------------------------------------------------- 重叠区比对


def overlap_alignment_error(cloud_a: np.ndarray, cloud_b: np.ndarray, *,
                            radius_mm: float = 10.0, max_dist_mm: float = 15.0,
                            voxel_mm: float = 3.0) -> dict[str, Any]:
    """两视角点云在重叠区的最近邻距离统计（不做融合，先看对不对得上）。

    规范口径：重叠区出现明显偏移时，先回查外参与深度尺度，保留主视角基线，
    而不是把错位的点直接平均进去。
    """
    a = np.asarray(cloud_a, float)
    b = np.asarray(cloud_b, float)
    if len(a) == 0 or len(b) == 0:
        return {"n_overlap": 0, "note": "空点云"}
    # 下采样控制计算量；重叠区判定用距离阈值
    a_ds, _, _ = voxel_downsample(a, voxel_mm)
    b_ds, _, _ = voxel_downsample(b, voxel_mm)
    idx = RadiusIndex(b_ds)
    dists = []
    for q in a_ds:
        j, d = idx.nearest(q, max_dist_mm)
        if j >= 0:
            dists.append(d)
    if not dists:
        return {"n_overlap": 0, "note": "重叠区内无对应点"}
    d = np.asarray(dists, float)
    return {
        "n_overlap": int(d.size),
        "n_a_downsampled": int(len(a_ds)),
        "n_b_downsampled": int(len(b_ds)),
        "overlap_ratio_a": float(d.size / len(a_ds)),
        "median_mm": float(np.median(d)),
        "rms_mm": float(np.sqrt(np.mean(d ** 2))),
        "p95_mm": float(np.percentile(d, 95)),
        "max_mm": float(np.max(d)),
        "radius_mm": radius_mm,
        "max_dist_mm": max_dist_mm,
        "note": "只统计两路都可见区的最近邻距离；不用于代替外参标定残差",
    }


# ---------------------------------------------------------------- ICP（可选）


def icp_refine(src: np.ndarray, dst: np.ndarray, T_init: Transform | None = None,
               *, voxel_mm: float = 3.0, max_corr_mm: float = 8.0,
               max_iter: int = 15, tol_mm: float = 1e-3,
               max_shift_mm: float = 5.0) -> tuple[Transform, dict[str, Any]]:
    """点到点 ICP，把 src 对齐到 dst。

    注意：**这是复核手段，不是标定手段**。规范要求外参由标定给出并附留出残差；
    ICP 只用来检查此刻两路点云的相对错位，位移超过 ``max_shift_mm`` 时
    应回查标定，而不是接受这个结果。
    """
    src_ds, _, _ = voxel_downsample(np.asarray(src, float), voxel_mm)
    dst_ds, _, _ = voxel_downsample(np.asarray(dst, float), voxel_mm)
    T = T_init or Transform.identity()
    idx = RadiusIndex(dst_ds)
    history: list[float] = []
    for _ in range(max_iter):
        p = T.apply(src_ds)
        src_pts, dst_pts = [], []
        for i, q in enumerate(p):
            j, d = idx.nearest(q, max_corr_mm)
            if j >= 0:
                src_pts.append(p[i])
                dst_pts.append(dst_ds[j])
        if len(src_pts) < 10:
            break
        A = np.asarray(src_pts)
        B = np.asarray(dst_pts)
        ca, cb = A.mean(axis=0), B.mean(axis=0)
        H = (A - ca).T @ (B - cb)
        U, _S, Vt = np.linalg.svd(H)
        D = np.eye(3)
        if np.linalg.det(Vt.T @ U.T) < 0:
            D[2, 2] = -1.0
        R = Vt.T @ D @ U.T
        t = cb - R @ ca
        T_delta = Transform(R=R, t=t)
        T = T_delta.compose(T)
        rms = float(np.sqrt(np.mean(np.sum((A @ R.T + t - B) ** 2, axis=1))))
        history.append(rms)
        if history and len(history) > 1 and abs(history[-2] - history[-1]) < tol_mm:
            break
    shift = float(np.linalg.norm(T.t))
    info = {
        "n_iter": len(history),
        "rms_mm": history[-1] if history else float("nan"),
        "shift_mm": shift,
        "rot_deg": float(np.degrees(np.arccos(np.clip((np.trace(T.R) - 1) / 2, -1.0, 1.0)))),
        "exceeds_shift_limit": bool(shift > max_shift_mm),
        "note": "ICP 仅作复核；位移超限应回查外参标定，不得直接把结果当作新外参",
    }
    return T, info


# ---------------------------------------------------------------- 分视角拟合后再融合


def fuse_sample_results(
    res_a,
    res_b,
    *,
    max_align_mm: float = 5.0,
    max_angle_deg: float = 25.0,
    conflict_policy: str = "primary",
):
    """分视角独立拟合后，在公共采样位按非公共方差逆加权融合。

    为什么不在原始点云层直接叠加：
    微小双机互标定残差会把重叠区原始点云拉厚，导致局部平面拟合残差 ``fit_rmse_mm``
    虚高甚至误触 ``fit_rmse_exceed``。先在主/辅视角各自独立拟合与估不确定度，
    再在公共采样位核查一致性后逆方差融合，既避免点云拉厚，又能显式标记冲突位。

    参数
    ----
    res_a : 主视角 ``SampleResult``（与 ``res_b`` 共用同一套预定采样位 ``point_id``）
    res_b : 补充视角 ``SampleResult``
    max_align_mm : 重叠区表面点三维位置差异容差（超限记为冲突、不盲目融合）
    max_angle_deg : 重叠区外法向夹角差异容差（超限记为冲突、不盲目融合）
    conflict_policy : 冲突位策略，``"primary"`` 保留主视角（默认），``"invalid"`` 置为无效
    """
    from .results import SampleResult
    from .surface import PointAttributes, grid_map_from_samples

    if conflict_policy not in ("primary", "invalid"):
        raise ValueError(f"conflict_policy 只能是 'primary' 或 'invalid'，收到 {conflict_policy!r}")
    a = res_a.attrs
    b = res_b.attrs
    m = len(a)
    if len(b) != m:
        raise ValueError(f"两视角采样位数不一致：{m} vs {len(b)}，必须在同一套预定采样位上融合")
    if not np.array_equal(a.point_id, b.point_id):
        raise ValueError("两视角 point_id 序列不一致，无法逐采样位对齐融合")

    va = np.asarray(a.valid_flag, dtype=int) == 1
    vb = np.asarray(b.valid_flag, dtype=int) == 1

    p_out = np.full((m, 3), np.nan)
    n_out = np.full((m, 3), np.nan)
    n_sigma = np.full(m, np.nan)
    n_sigma_pca = np.full(m, np.nan)
    rmse = np.full(m, np.nan)
    depth_sigma = np.full(m, np.nan)
    inc = np.asarray(a.incidence_deg, dtype=float).copy()
    nbr = np.zeros(m, dtype=int)
    planarity = np.full(m, np.nan)
    curvature = np.full(m, np.nan)
    d_signed = np.full(m, np.nan)
    valid = np.zeros(m, dtype=int)
    reason = np.asarray(a.invalid_reason, dtype=object).copy()
    radius_arr = np.asarray(a.radius_mm, dtype=float).copy()

    sources = np.full(m, "both_invalid", dtype=object)
    overlap_dists: list[float] = []
    overlap_angs: list[float] = []
    conflict_ids: list[int] = []

    def _copy_from(src: PointAttributes, i: int) -> None:
        p_out[i] = src.p[i]
        n_out[i] = src.n[i]
        n_sigma[i] = src.n_sigma_deg[i]
        n_sigma_pca[i] = src.n_sigma_pca_deg[i]
        rmse[i] = src.fit_rmse_mm[i]
        depth_sigma[i] = src.depth_sigma_mm[i]
        nbr[i] = src.n_neighbors[i]
        planarity[i] = src.planarity[i]
        curvature[i] = src.curvature[i]
        d_signed[i] = src.d_signed_mm[i]
        valid[i] = 1
        reason[i] = ""

    def _pos_var(src: PointAttributes, i: int) -> float:
        # 非公共位置方差：局部拟合残差 + 邻域深度噪声折减项
        r = float(src.fit_rmse_mm[i]) if np.isfinite(src.fit_rmse_mm[i]) else 0.0
        ds = float(src.depth_sigma_mm[i]) if np.isfinite(src.depth_sigma_mm[i]) else 0.0
        n_n = max(int(src.n_neighbors[i]), 1)
        var = (r ** 2) / n_n + (ds ** 2) / n_n
        if not np.isfinite(var) or var <= 1e-12:
            var = max(ds ** 2, r ** 2, 1.0)
        return float(var)

    def _ang_var(src: PointAttributes, i: int) -> float:
        s = float(src.n_sigma_deg[i]) if np.isfinite(src.n_sigma_deg[i]) else float(src.n_sigma_pca_deg[i])
        if not np.isfinite(s) or s <= 1e-6:
            return 1.0
        return float(s ** 2)

    for i in range(m):
        if va[i] and not vb[i]:
            _copy_from(a, i)
            sources[i] = "primary_only"
        elif vb[i] and not va[i]:
            _copy_from(b, i)
            # 入射角字段若主视角已有先验值则保留，否则填补充视角入射角
            if not np.isfinite(inc[i]):
                inc[i] = b.incidence_deg[i]
            sources[i] = "secondary_fill"
        elif va[i] and vb[i]:
            pa, pb = a.p[i], b.p[i]
            na, nb = a.n[i], b.n[i]
            na_u = na / max(float(np.linalg.norm(na)), 1e-12)
            nb_u = nb / max(float(np.linalg.norm(nb)), 1e-12)
            # 先按主视角对齐方向再算夹角
            if float(np.dot(na_u, nb_u)) < 0:
                nb_u = -nb_u
            dist_ab = float(np.linalg.norm(pa - pb))
            ang_ab = float(np.degrees(np.arccos(np.clip(float(np.dot(na_u, nb_u)), -1.0, 1.0))))
            overlap_dists.append(dist_ab)
            overlap_angs.append(ang_ab)

            if dist_ab > max_align_mm or ang_ab > max_angle_deg:
                conflict_ids.append(int(a.point_id[i]))
                sources[i] = "conflict"
                if conflict_policy == "primary":
                    _copy_from(a, i)
                else:
                    valid[i] = 0
                    reason[i] = "outlier"
                continue

            # 逆方差加权融合位置与外法向
            wpa = 1.0 / _pos_var(a, i)
            wpb = 1.0 / _pos_var(b, i)
            wp_sum = wpa + wpb
            p_f = (wpa * pa + wpb * pb) / wp_sum

            wna = 1.0 / _ang_var(a, i)
            wnb = 1.0 / _ang_var(b, i)
            wn_sum = wna + wnb
            n_vec = wna * na_u + wnb * nb_u
            n_norm = float(np.linalg.norm(n_vec))
            n_f = (n_vec / n_norm) if n_norm > 1e-12 else na_u

            p_out[i] = p_f
            n_out[i] = n_f
            # 融合后非公共不确定度按 1/√(Σw) 合成
            if np.isfinite(a.n_sigma_deg[i]) and np.isfinite(b.n_sigma_deg[i]):
                n_sigma[i] = float(np.sqrt(1.0 / (1.0 / max(a.n_sigma_deg[i] ** 2, 1e-12)
                                                  + 1.0 / max(b.n_sigma_deg[i] ** 2, 1e-12))))
            else:
                n_sigma[i] = a.n_sigma_deg[i] if np.isfinite(a.n_sigma_deg[i]) else b.n_sigma_deg[i]
            if np.isfinite(a.n_sigma_pca_deg[i]) and np.isfinite(b.n_sigma_pca_deg[i]):
                n_sigma_pca[i] = float(np.sqrt(1.0 / (1.0 / max(a.n_sigma_pca_deg[i] ** 2, 1e-12)
                                                      + 1.0 / max(b.n_sigma_pca_deg[i] ** 2, 1e-12))))
            else:
                n_sigma_pca[i] = a.n_sigma_pca_deg[i] if np.isfinite(a.n_sigma_pca_deg[i]) else b.n_sigma_pca_deg[i]
            if np.isfinite(a.depth_sigma_mm[i]) and np.isfinite(b.depth_sigma_mm[i]):
                depth_sigma[i] = float(np.sqrt(1.0 / (1.0 / max(a.depth_sigma_mm[i] ** 2, 1e-12)
                                                      + 1.0 / max(b.depth_sigma_mm[i] ** 2, 1e-12))))
            else:
                depth_sigma[i] = a.depth_sigma_mm[i] if np.isfinite(a.depth_sigma_mm[i]) else b.depth_sigma_mm[i]

            rmse[i] = float(np.sqrt((wpa * (a.fit_rmse_mm[i] ** 2) + wpb * (b.fit_rmse_mm[i] ** 2)) / wp_sum))
            nbr[i] = int(a.n_neighbors[i]) + int(b.n_neighbors[i])
            planarity[i] = float((wpa * a.planarity[i] + wpb * b.planarity[i]) / wp_sum)
            curvature[i] = float((wpa * a.curvature[i] + wpb * b.curvature[i]) / wp_sum)
            if res_a.ref.mode == "calibrated":
                d_signed[i] = float(res_a.ref.signed_distance(p_f.reshape(1, 3))[0])
            valid[i] = 1
            reason[i] = ""
            sources[i] = "fused"
        else:
            valid[i] = 0
            sources[i] = "both_invalid"

    attrs = PointAttributes(
        point_id=a.point_id.copy(), p=p_out, n=n_out,
        n_sigma_deg=n_sigma, n_sigma_pca_deg=n_sigma_pca,
        fit_rmse_mm=rmse, depth_sigma_mm=depth_sigma,
        incidence_deg=inc, radius_mm=radius_arr, n_neighbors=nbr,
        planarity=planarity, curvature=curvature, d_signed_mm=d_signed,
        valid_flag=valid, invalid_reason=reason, fit_type=a.fit_type,
    )

    grid = None
    if res_a.grid is not None and "roi" in res_a.meta:
        roi = res_a.meta["roi"]
        grid = grid_map_from_samples(
            attrs, res_a.query_u, res_a.query_v,
            roi["u_range"], roi["v_range"], float(roi["step_mm"]),
        )

    od = np.asarray(overlap_dists, float)
    oa = np.asarray(overlap_angs, float)
    summary = {
        "fusion_mode": "late_sample_level",
        "n_samples": int(m),
        "n_primary_only": int(np.sum(sources == "primary_only")),
        "n_secondary_fill": int(np.sum(sources == "secondary_fill")),
        "n_fused": int(np.sum(sources == "fused")),
        "n_conflict": int(np.sum(sources == "conflict")),
        "n_both_invalid": int(np.sum(sources == "both_invalid")),
        "conflict_policy": conflict_policy,
        "conflict_point_ids": conflict_ids,
        "max_align_mm": float(max_align_mm),
        "max_angle_deg": float(max_angle_deg),
        "overlap_n": int(od.size),
        "overlap_dist_median_mm": float(np.median(od)) if od.size else float("nan"),
        "overlap_dist_p95_mm": float(np.percentile(od, 95)) if od.size else float("nan"),
        "overlap_angle_median_deg": float(np.median(oa)) if oa.size else float("nan"),
        "overlap_angle_p95_deg": float(np.percentile(oa, 95)) if oa.size else float("nan"),
    }
    meta = dict(res_a.meta)
    base_pid = str(res_a.meta.get("path_id", "GRID"))
    meta.update({
        "path_id": base_pid if base_pid.endswith("_DUAL") else f"{base_pid}_DUAL",
        "fusion_mode": "late_sample_level",
        "late_fusion": summary,
        "secondary_acq_id": res_b.acq_id,
        "camera": f"{res_a.meta.get('camera', 'V1')}+{res_b.meta.get('camera', 'V2')}",
    })
    ratio = float(np.nanmean([res_a.cloud_valid_ratio, res_b.cloud_valid_ratio]))
    return SampleResult(
        acq_id=res_a.acq_id,
        object_id=res_a.object_id,
        pose_id=res_a.pose_id,
        view_set="dual",
        attrs=attrs,
        query_u=res_a.query_u.copy(),
        query_v=res_a.query_v.copy(),
        truth_p=res_a.truth_p.copy(),
        truth_n=res_a.truth_n.copy(),
        ref=res_a.ref,
        grid=grid,
        cloud_valid_ratio=ratio,
        cloud=res_a.cloud,
        meta=meta,
    )
