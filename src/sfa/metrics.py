"""报告指标：重复性、平板噪声、检出限、误差汇总、分层统计、配对对照与判定差异。

对应技术路线 ⑦（重复性、检出限、覆盖率统计）与相邻的对照统计。
⑧（单视角与双视角配对对照），以及《预实验方案》§4.2「收益须按入射角分层
报告」。指标目标值取自《一阶段规划_工作版》§7 指标 1–3。

统一口径（见 ``config.frozen_spec``）：

- 长度一律 mm，角度一律度；
- 报告置信水平一律 P95（``config.METRIC_PERCENTILE``）；1σ 只用于预算内部，
  不得把 1σ 当 P95 报告；
- 覆盖率分母是**全部预定采样位**，缺测位不得从分母里剔除；
- 缺失值用 ``np.nan``，不用 0 或 -1 填充；
- 空输入通常返回带 ``"note": "无数据"`` 的空结构。三规则要求至少一条非空采样序列。

    **本模块不做误差传递模型**：这里只统计与对照，不合成下游误差预算。
σ_geo / σ_total，也不据此判断覆盖率是否由模型偏差引起。
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Sequence

import numpy as np

from . import config as C
from .config import ProcessConfig
from .results import SampleResult
from .surface import ReferenceSurface

# ---------------------------------------------------------------- 模块常量

#: 稳健正态一致系数：1.4826 × MAD ≈ 1σ。
#: 与 ``noise.repeat_sigma`` 同一口径（正态下 MAD = 0.6745σ）。
MAD_TO_SIGMA: float = 1.4826

#: 指标目标值，来源《一阶段规划_工作版》§7 指标 1–3（讨论值，仅对 MAT-A 成立）：
#: 1 表面距离误差 P95 ≤ 5 mm；2 法向角误差 P95 ≤ 8°；3 有效表面点比例 ≥ 85%。
TARGET_E_N_ABS_P95_MM: float = 5.0
TARGET_ANGLE_P95_DEG: float = 8.0
TARGET_COVERAGE: float = 0.85

#: 空输入的统一说明，规范要求空结构显式标注而不是抛异常。
NOTE_EMPTY: str = "无数据"

#: 检出限归属半径：距凸起中心 ``r <= 2·bump.sigma`` 的点才算该凸起。
#: 来源：一阶段 metrics 交接约定（detection_limit 判定步骤 1）。
DETECT_ROI_SIGMA_FACTOR: float = 2.0

#: 检出限定位核心区阈值：``d_signed > 0.5·peak`` 的点用于求质心。
#: 来源：一阶段 metrics 交接约定（detection_limit 判定步骤 3）。
DETECT_CORE_PEAK_FRAC: float = 0.5


# ---------------------------------------------------------------- 小工具


def _finite(values: Any) -> np.ndarray:
    """转成一维 float 数组并剔除 NaN / inf。"""
    a = np.asarray(values, dtype=float).reshape(-1)
    return a[np.isfinite(a)]


def _p95(values: Any) -> float:
    """P95；无有限值时返回 NaN。"""
    a = _finite(values)
    return float(np.percentile(a, C.METRIC_PERCENTILE)) if a.size else float("nan")


def _median(values: Any) -> float:
    a = _finite(values)
    return float(np.median(a)) if a.size else float("nan")


def _rms(values: Any) -> float:
    a = _finite(values)
    return float(np.sqrt(np.mean(a ** 2))) if a.size else float("nan")


def _std(values: Any) -> float:
    """样本标准差（ddof=1）；少于 2 个有限值时返回 NaN。"""
    a = _finite(values)
    return float(np.std(a, ddof=1)) if a.size >= 2 else float("nan")


def _require_p95(cfg: ProcessConfig) -> None:
    """确认运行配置仍按 P95 报告口径，避免把 1σ 混入报告键 ``*_p95_*``。"""
    if float(C.METRIC_PERCENTILE) not in tuple(cfg.percentiles):
        raise ValueError(
            f"cfg.percentiles 必须包含 {C.METRIC_PERCENTILE:g}："
            "报告口径统一为 P95，不可用其他分位替代（规划书 §7）"
        )


# ---------------------------------------------------------------- 入射角分档


def bin_incidence(incidence_deg: Any, bins: Sequence[tuple[float, float, str]] | None = None
                  ) -> np.ndarray:
    """按入射角给每个采样位贴档名。

    参数
    ----
    incidence_deg : 标量或数组，单位度；允许 NaN。
    bins : ``(lo, hi, name)`` 序列；默认取冻结口径 ``config.INCIDENCE_BINS``
        （<30° / 30–60° / >60°）。区间**左闭右开**，最后一档右闭到 180°。

    返回
    ----
    np.ndarray
        与输入同形状的字符串数组；不在任何档内或为 NaN 的位置给 ``""``。

    口径依据：《预实验方案》§4.2 的三档分层。
    """
    rules = tuple(C.INCIDENCE_BINS if bins is None else bins)
    if not rules:
        raise ValueError("入射角分档 bins 不能为空")
    for lo, hi, name in rules:
        if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
            raise ValueError(f"入射角分档非法：({lo!r}, {hi!r}, {name!r})，要求有限且 lo < hi")

    arr = np.asarray(incidence_deg, dtype=float)
    flat = arr.reshape(-1)
    names = np.full(flat.size, "", dtype=object)
    last = len(rules) - 1
    for i, (lo, hi, name) in enumerate(rules):
        # 左闭右开；最后一档右闭，保证 180° 有归属
        inside = (flat >= lo) & ((flat <= hi) if i == last else (flat < hi))
        names[inside] = str(name)
    return names.astype(str).reshape(arr.shape)


# ---------------------------------------------------------------- 重复性


def repeatability(results: list[SampleResult]) -> dict:
    """同一 ``(object_id, pose_id, view_set)`` 下重复采集的逐点波动。

    各条采集的 ``attrs.point_id`` 指同一套采样网格。对每个采样位，取该位在
    **所有**采集上均有效（``valid_flag == 1`` 且 ``d_signed_mm`` 有限）时的
    有符号偏差样本标准差（ddof=1，至少 2 条采集），得到逐点 σ；再汇总中位、
    RMS 与 P95。单位 mm，1σ 口径（用于设计判断，不与 P95 指标混用）。

    参数
    ----
    results : 若干条采集结果；同一键下条数即重复采集次数。

    返回
    ----
    dict
        ``groups``：每个分组的 ``n_acq``、``n_points``（能算 σ 的采样位数）、
        ``sigma_mm_median`` / ``sigma_mm_rms`` / ``sigma_mm_p95``、
        ``mean_d_mm``（各次在共同采样位上 d_signed 均值的均值）、
        ``per_point_sigma_mm``。
        ``overall``：``n_groups``、全部逐点 σ 汇总的 ``sigma_mm_median`` /
        ``sigma_mm_rms``、``worst_group``（按组中位 σ 最大者，精简摘要）。
        ``note``：固定说明。

    空输入返回 ``groups=[]`` 且 ``note="无数据"``。缺测位不参与该位 σ 的计算，
    但也不做任何插补。
    """
    if not results:
        return {
            "groups": [],
            "overall": {"n_groups": 0, "sigma_mm_median": float("nan"),
                        "sigma_mm_rms": float("nan"), "worst_group": None},
            "note": NOTE_EMPTY,
        }

    buckets: dict[tuple[str, Any, str], list[SampleResult]] = defaultdict(list)
    for r in results:
        buckets[(r.object_id, r.pose_id, r.view_set)].append(r)

    groups_out: list[dict] = []
    pooled_sigma: list[np.ndarray] = []

    for key in sorted(buckets, key=lambda k: (str(k[0]), str(k[1]), str(k[2]))):
        rs = buckets[key]
        tables: list[dict[int, tuple[float, bool]]] = []
        common: set[int] | None = None
        for r in rs:
            d = np.asarray(r.attrs.d_signed_mm, dtype=float)
            pid = np.asarray(r.attrs.point_id, dtype=int)
            valid = np.asarray(r.attrs.valid_flag, dtype=int) == 1
            if d.size != pid.size:
                raise ValueError(
                    f"采集 {r.acq_id!r} 的 d_signed_mm 与 point_id 长度不一致："
                    f"{d.size} vs {pid.size}"
                )
            ok = valid & np.isfinite(d)
            table = {int(p): (float(x), bool(o)) for p, x, o in zip(pid, d, ok)}
            tables.append(table)
            common = set(table) if common is None else (common & set(table))
        common_ids = sorted(common or ())

        sigmas: list[float] = []
        for pid_ in common_ids:
            vals = [t[pid_][0] for t in tables]
            if len(vals) >= 2 and all(t[pid_][1] for t in tables):
                sigmas.append(float(np.std(vals, ddof=1)))

        per_acq_mean: list[float] = []
        for t in tables:
            vals = [t[p][0] for p in common_ids if t[p][1]]
            if vals:
                per_acq_mean.append(float(np.mean(vals)))

        sigma_arr = np.asarray(sigmas, dtype=float)
        pooled_sigma.append(sigma_arr)
        groups_out.append({
            "object_id": key[0],
            "pose_id": key[1],
            "view_set": key[2],
            "n_acq": len(rs),
            "n_points": len(sigmas),
            "sigma_mm_median": _median(sigma_arr),
            "sigma_mm_rms": _rms(sigma_arr),
            "sigma_mm_p95": _p95(sigma_arr),
            "mean_d_mm": float(np.mean(per_acq_mean)) if per_acq_mean else float("nan"),
            "per_point_sigma_mm": [float(v) for v in sigmas],
        })

    all_sigma = np.concatenate(pooled_sigma) if pooled_sigma else np.zeros(0)
    finite_groups = [g for g in groups_out if np.isfinite(g["sigma_mm_median"])]
    worst = max(finite_groups, key=lambda g: g["sigma_mm_median"]) if finite_groups else None
    worst_group = None
    if worst is not None:
        worst_group = {k: worst[k] for k in
                       ("object_id", "pose_id", "view_set", "n_acq", "n_points",
                        "sigma_mm_median")}

    return {
        "groups": groups_out,
        "overall": {
            "n_groups": len(groups_out),
            "sigma_mm_median": _median(all_sigma),
            "sigma_mm_rms": _rms(all_sigma),
            "worst_group": worst_group,
        },
        "note": "平板重复测量波动（1σ），单位 mm",
    }


# ---------------------------------------------------------------- 平板噪声


def plate_noise_level(cloud: np.ndarray, ref: ReferenceSurface) -> dict:
    """单次采集点云相对参考面的波动，稳健 1σ = 1.4826 × MAD。

    参数
    ----
    cloud : (N, 3) 点云，mm。
    ref : 参考面；偏差用 ``ref.signed_distance`` 计算，单位 mm。

    返回
    ----
    dict
        ``sigma_mm``（稳健 1σ）、``n_points``（有限偏差点数）、
        ``method``（固定为 ``"1.4826*MAD"``）、``p95_abs_mm`` 与 ``median_mm``。
        无有限点时各数值为 NaN，并附 ``note="无数据"``。

    口径依据：《一阶段规划_工作版》§7 指标 11 的重复性/波动口径；用 MAD 是为了
    抑制偶发飞点，且与 ``noise.repeat_sigma`` 的稳健估计一致。本函数给的是
    1σ，不是 P95；P95 由 ``p95_abs_mm`` 单独给出。
    """
    d = _finite(ref.signed_distance(np.asarray(cloud, dtype=float)))
    if d.size == 0:
        return {
            "sigma_mm": float("nan"),
            "n_points": 0,
            "method": "1.4826*MAD",
            "p95_abs_mm": float("nan"),
            "median_mm": float("nan"),
            "note": NOTE_EMPTY,
        }
    med = float(np.median(d))
    mad = float(np.median(np.abs(d - med)))
    return {
        "sigma_mm": MAD_TO_SIGMA * mad,
        "n_points": int(d.size),
        "method": "1.4826*MAD",
        "p95_abs_mm": _p95(np.abs(d)),
        "median_mm": med,
    }


# ---------------------------------------------------------------- 检出限


def bump_peak(cloud, ref, center, radius):
    """Return the local signed P95 and the peak centroid error, in millimeters."""
    points = np.asarray(cloud, dtype=float)
    d = np.asarray(ref.signed_distance(points), dtype=float)
    u, v = ref.to_uv(points)
    in_roi = (np.hypot(u - center[0], v - center[1]) <= radius) & np.isfinite(d)
    if not in_roi.any():
        return float("nan"), float("nan")
    peak = float(np.percentile(d[in_roi], C.METRIC_PERCENTILE))
    core = in_roi & (d > DETECT_CORE_PEAK_FRAC * peak)
    if peak <= 0 or not core.any():
        return peak, float("nan")
    return peak, float(np.hypot(np.mean(u[core]) - center[0], np.mean(v[core]) - center[1]))


def detection_limit(items: list[dict], cfg: ProcessConfig, sigma_mm: float) -> dict:
    """凸起梯度检出限：按「位置正确 + 高度误差在容差内 + 峰值高于 k·σ」判定。

    **坐标近似（重要前提）**：把 ``bump.x`` / ``bump.y`` 直接当作参考面内坐标
    ``(u, v)`` 使用，即假定凸起所在参考件系的 x / y 轴与 ``ReferenceSurface`` 的
    ``u_axis`` / ``v_axis`` 同向、原点一致。真实流程中若参考件存在位姿，应先用
    ``bump`` 中心在参考件系里的坐标经同一旋转平移到 ``(u, v)``；本函数不做该变换。
    在该前提下，距中心 ``r <= 2·bump.sigma`` 的范围才归属该凸起。

    参数
    ----
    items : 每项 ``{"bump": Bump, "cloud": (N,3), "ref": ReferenceSurface,
        "acq_id": str, "pose_id": int}``，即一次采集的点云与凸起标称参数。
    cfg : 运行配置；使用 ``repeat_k_sigma``、``detect_pos_tol_mm``、
        ``detect_height_tol_frac``、``detect_height_tol_min_mm``。
    sigma_mm : 平板重复测量波动（1σ），mm；通常由 ``plate_noise_level`` 给出。

    判定（逐次采集）
    ----------------
    1. ``peak = percentile(d_signed[r <= 2σ_bump], 95)``；
    2. 定位质心：``d_signed > 0.5·peak`` 的点的 (u, v) 均值，与中心距离为
       ``pos_err_mm``；
    3. 判检：``peak >= cfg.repeat_k_sigma·sigma_mm`` 且
       ``pos_err_mm <= cfg.detect_pos_tol_mm`` 且
       ``|peak − h| <= max(cfg.detect_height_tol_frac·h,
       cfg.detect_height_tol_min_mm)``。

    返回
    ----
    dict
        ``per_class``：按 ``(label, h)`` 聚合，含 ``n_trials`` / ``n_detected`` /
        ``detection_rate`` / ``peak_median_mm`` / ``peak_std_mm`` /
        ``pos_err_median_mm`` / ``height_err_median_mm`` / ``detected``
        （``detection_rate == 1.0`` 才为 True）。
        ``detection_limit_mm``：所有被稳定检出的档里最小的 h；没有则 None。
        ``rule``：本次使用的判据参数快照。``note``：检出限定义。

    空输入返回空结构并标注 ``note="无数据"``。
    """
    rule = {
        "k_sigma": float(cfg.repeat_k_sigma),
        "pos_tol_mm": float(cfg.detect_pos_tol_mm),
        "height_tol_frac": float(cfg.detect_height_tol_frac),
        "height_tol_min_mm": float(cfg.detect_height_tol_min_mm),
        "sigma_mm": float(sigma_mm),
        "min_response": float(cfg.detect_min_response),
    }
    note = "检出限定义为全部重复采集中均被稳定检出（位置正确且高度误差在容差内）的那一档高度"
    if not items:
        return {"per_class": [], "detection_limit_mm": None, "rule": rule,
                "note": NOTE_EMPTY}

    per_item: list[dict] = []
    for item in items:
        bump = item["bump"]
        peak, pos_err = bump_peak(item["cloud"], item["ref"], (float(bump.x), float(bump.y)),
                                  DETECT_ROI_SIGMA_FACTOR * float(bump.sigma))
        height_err = float("nan")
        detected = False
        height_gate = False

        response = float("nan")
        if np.isfinite(peak):
            height_err = peak - float(bump.h)
            response = peak / float(bump.h) if float(bump.h) > 0 else float("nan")
            tol_h = max(cfg.detect_height_tol_frac * float(bump.h),
                        cfg.detect_height_tol_min_mm)
            height_gate = bool(np.isfinite(height_err) and abs(height_err) <= tol_h)
            response_gate = bool(np.isfinite(response)
                                 and response >= float(cfg.detect_min_response))
            detected = bool(
                np.isfinite(peak)
                and peak >= cfg.repeat_k_sigma * float(sigma_mm)
                and np.isfinite(pos_err)
                and pos_err <= cfg.detect_pos_tol_mm
                and response_gate
            )

        per_item.append({
            "label": str(bump.label),
            "h_mm": float(bump.h),
            "acq_id": str(item.get("acq_id", "")),
            "pose_id": item.get("pose_id", None),
            "peak_mm": peak,
            "pos_err_mm": pos_err,
            "height_err_mm": height_err,
            "response": response,
            "height_gate": height_gate,
            "detected": detected,
        })

    buckets: dict[tuple[str, float], list[dict]] = defaultdict(list)
    for rec in per_item:
        buckets[(rec["label"], rec["h_mm"])].append(rec)

    per_class: list[dict] = []
    for (label, h) in sorted(buckets, key=lambda k: (k[1], k[0])):
        recs = buckets[(label, h)]
        n_trials = len(recs)
        n_detected = sum(1 for rec in recs if rec["detected"])
        peaks = [rec["peak_mm"] for rec in recs]
        pos = [rec["pos_err_mm"] for rec in recs]
        herr = [rec["height_err_mm"] for rec in recs]
        resp = [rec["response"] for rec in recs]
        n_height_gate = sum(1 for rec in recs if rec["height_gate"])
        rate = n_detected / n_trials if n_trials else float("nan")
        per_class.append({
            "label": label,
            "h_mm": h,
            "n_trials": n_trials,
            "n_detected": n_detected,
            "detection_rate": float(rate),
            "peak_median_mm": _median(peaks),
            "peak_std_mm": _std(peaks),
            "pos_err_median_mm": _median(pos),
            "height_err_median_mm": _median(herr),
            "response_median": _median(resp),
            "height_gate_rate": (n_height_gate / n_trials) if n_trials else float("nan"),
            "detected": bool(rate == 1.0) if n_trials else False,
        })

    detected_h = [c["h_mm"] for c in per_class if c["detected"]]
    limit = min(detected_h) if detected_h else None
    return {
        "per_class": per_class,
        "detection_limit_mm": float(limit) if limit is not None else None,
        "rule": rule,
        "note": note,
    }


# ---------------------------------------------------------------- 误差汇总


def _pool_errors(results: Sequence[SampleResult]) -> dict[str, Any]:
    """把若干条结果的误差数组按有效位拼接（不做分位数平均）。"""
    e_n: list[np.ndarray] = []
    ang: list[np.ndarray] = []
    e_3d: list[np.ndarray] = []
    n_total = 0
    n_valid = 0
    for r in results:
        es = r.errors()
        mask = np.asarray(es.mask, dtype=bool)
        n_total += int(mask.size)
        n_valid += int(np.count_nonzero(mask))
        e_n.append(np.asarray(es.e_n_mm, dtype=float)[mask])
        ang.append(np.asarray(es.angle_deg, dtype=float)[mask])
        e_3d.append(np.asarray(es.e_3d_mm, dtype=float)[mask])
    return {
        "e_n": np.concatenate(e_n) if e_n else np.zeros(0),
        "angle": np.concatenate(ang) if ang else np.zeros(0),
        "e_3d": np.concatenate(e_3d) if e_3d else np.zeros(0),
        "n_total": n_total,
        "n_valid": n_valid,
    }


def _error_summary_block(pool: dict[str, Any], n_results: int) -> dict[str, Any]:
    e_n = _finite(pool["e_n"])
    ang = _finite(pool["angle"])
    e_3d = _finite(pool["e_3d"])
    n_total = int(pool["n_total"])
    n_valid = int(pool["n_valid"])
    return {
        "n_results": n_results,
        "n_samples": n_total,
        "coverage": float(n_valid / n_total) if n_total else float("nan"),
        "e_n_abs_p95_mm": _p95(np.abs(e_n)) if e_n.size else float("nan"),
        "angle_p95_deg": _p95(ang),
        "e_3d_p95_mm": _p95(e_3d),
        "e_n_median_mm": _median(e_n),
    }


def error_summary(results: list[SampleResult], cfg: ProcessConfig) -> dict:
    """按对象汇总位置/法向误差与覆盖率，并给出总体的指标 1/2/3 讨论值。

    每个对象把其各条结果的误差数组**拼接后统一算分位数**（不先算各条分位数
    再平均）；``overall`` 同理，把所有结果一起拼接。``coverage`` 的分母是全部
    预定采样位（含缺测位），分子是有效位。

    参数
    ----
    results : 采集结果列表。
    cfg : 运行配置；``cfg.percentiles`` 必须包含 P95（报告口径）。

    返回
    ----
    dict
        ``per_object`` / ``overall``：``n_results``、``n_samples``、``coverage``、
        ``e_n_abs_p95_mm``、``angle_p95_deg``、``e_3d_p95_mm``、``e_n_median_mm``。
        ``targets``：规划书 §7 指标 1–3 的讨论值（5 mm / 8° / 0.85）。
        ``pass``：逐项是否达标（无数据时为 False）。
        ``note``：说明目标值仅对 MAT-A 成立。

    空输入返回空结构并标注 ``note="无数据"``。本函数不做误差传递合成。
    """
    _require_p95(cfg)
    targets = {
        "e_n_abs_p95_mm": TARGET_E_N_ABS_P95_MM,
        "angle_p95_deg": TARGET_ANGLE_P95_DEG,
        "coverage": TARGET_COVERAGE,
    }
    note = "指标 1/2/3 的讨论值；仅对 MAT-A 成立"
    if not results:
        overall = _error_summary_block(
            {"e_n": np.zeros(0), "angle": np.zeros(0), "e_3d": np.zeros(0),
             "n_total": 0, "n_valid": 0},
            0,
        )
        return {
            "per_object": {},
            "overall": overall,
            "targets": targets,
            "pass": {"e_n": False, "angle": False, "coverage": False},
            "note": NOTE_EMPTY,
        }

    buckets: dict[str, list[SampleResult]] = defaultdict(list)
    for r in results:
        buckets[r.object_id].append(r)

    per_object: dict[str, dict] = {}
    for obj in sorted(buckets, key=str):
        rs = buckets[obj]
        per_object[obj] = _error_summary_block(_pool_errors(rs), len(rs))

    overall = _error_summary_block(_pool_errors(results), len(results))
    passed = {
        "e_n": bool(np.isfinite(overall["e_n_abs_p95_mm"])
                    and overall["e_n_abs_p95_mm"] <= targets["e_n_abs_p95_mm"]),
        "angle": bool(np.isfinite(overall["angle_p95_deg"])
                      and overall["angle_p95_deg"] <= targets["angle_p95_deg"]),
        "coverage": bool(np.isfinite(overall["coverage"])
                         and overall["coverage"] >= targets["coverage"]),
    }
    return {
        "per_object": per_object,
        "overall": overall,
        "targets": targets,
        "pass": passed,
        "note": note,
    }


# ---------------------------------------------------------------- 分层统计


def layered_stats(results: list[SampleResult], cfg: ProcessConfig) -> dict:
    """按入射角档分层统计覆盖率与误差。

    用每个采样位的 ``attrs.incidence_deg`` 分档（``cfg.incidence_bins``）。
    ``n`` 是该档的预定采样位数（含缺测位）；``coverage`` = 该档有效位 / 该档
    总位，分母不剔除缺测位。

    **不可归属说明**：缺测位的 ``incidence_deg`` 通常为 NaN（局部法向未估计），
    无法贴档。这些位不会悄悄消失：其数量记在顶层 ``n_unassigned`` 里，需在
    报告中单列，不能并入任何一档的分母。

    参数
    ----
    results : 采集结果列表。
    cfg : 运行配置；使用 ``incidence_bins`` 与 ``percentiles``（须含 P95）。

    返回
    ----
    dict
        ``bins``：每档 ``name``、``range``、``n``、``coverage``、
        ``e_n_abs_p95_mm``、``e_n_median_mm``、``angle_p95_deg``、
        ``n_sigma_deg_median``。
        ``n_unassigned``：无法归属任何档的采样位数。
        ``note``：分层必要性说明。

    空输入时各档 ``n=0``、数值为 NaN，并标注 ``note="无数据"``。
    """
    _require_p95(cfg)
    bins = tuple(cfg.incidence_bins)
    note = "按全表面平均会把高曲率/遮挡区的收益稀释掉，必须分层报告"

    n_total = np.zeros(len(bins), dtype=int)
    n_valid = np.zeros(len(bins), dtype=int)
    e_n_bins: list[list[np.ndarray]] = [[] for _ in bins]
    ang_bins: list[list[np.ndarray]] = [[] for _ in bins]
    sig_bins: list[list[np.ndarray]] = [[] for _ in bins]
    n_unassigned = 0

    for r in results:
        a = r.attrs
        inc = np.asarray(a.incidence_deg, dtype=float)
        valid = np.asarray(a.valid_flag, dtype=int) == 1
        es = r.errors()
        e_n = np.asarray(es.e_n_mm, dtype=float)
        ang = np.asarray(es.angle_deg, dtype=float)
        n_sigma = np.asarray(a.n_sigma_deg, dtype=float)
        names = bin_incidence(inc, bins)
        n_unassigned += int(np.count_nonzero(names == ""))

        for i, (lo, hi, name) in enumerate(bins):
            m = names == str(name)
            n_total[i] += int(np.count_nonzero(m))
            v = m & valid
            n_valid[i] += int(np.count_nonzero(v))
            if v.any():
                e_n_bins[i].append(e_n[v])
                ang_bins[i].append(ang[v])
                sig_bins[i].append(n_sigma[v])

    bins_out: list[dict] = []
    for i, (lo, hi, name) in enumerate(bins):
        n = int(n_total[i])
        vals = int(n_valid[i])
        e_n_all = np.concatenate(e_n_bins[i]) if e_n_bins[i] else np.zeros(0)
        ang_all = np.concatenate(ang_bins[i]) if ang_bins[i] else np.zeros(0)
        sig_all = np.concatenate(sig_bins[i]) if sig_bins[i] else np.zeros(0)
        bins_out.append({
            "name": str(name),
            "range": [float(lo), float(hi)],
            "n": n,
            "coverage": float(vals / n) if n else float("nan"),
            "e_n_abs_p95_mm": _p95(np.abs(e_n_all)) if e_n_all.size else float("nan"),
            "e_n_median_mm": _median(e_n_all),
            "angle_p95_deg": _p95(ang_all),
            "n_sigma_deg_median": _median(sig_all),
        })

    return {
        "bins": bins_out,
        "n_unassigned": int(n_unassigned),
        "note": NOTE_EMPTY if not results else note,
    }


# ---------------------------------------------------------------- 配对对照


def _paired_side(results: Sequence[SampleResult]) -> dict[int, dict[str, Any]]:
    """同一 ``(object_id, pose_id)`` 下的逐采样位记录：point_id → 有效标志与误差。"""
    table: dict[int, dict[str, Any]] = {}
    for r in results:
        a = r.attrs
        es = r.errors()
        mask = np.asarray(es.mask, dtype=bool)
        e_n = np.asarray(es.e_n_mm, dtype=float)
        ang = np.asarray(es.angle_deg, dtype=float)
        for i, pid in enumerate(np.asarray(a.point_id, dtype=int).tolist()):
            rec = table.setdefault(pid, {"valid": False, "e_n": [], "angle": []})
            if mask[i]:
                rec["valid"] = True
                if np.isfinite(e_n[i]):
                    rec["e_n"].append(float(e_n[i]))
                if np.isfinite(ang[i]):
                    rec["angle"].append(float(ang[i]))
    return table


def paired_compare(results_a: list[SampleResult], results_b: list[SampleResult],
                   label_a: str, label_b: str, cfg: ProcessConfig) -> dict:
    """两组结果按 ``(object_id, pose_id)`` 配对、组内按 ``point_id`` 对齐后对照。

    不预设 a、b 哪一组更好：所有 ``delta_*`` 一律定义为 ``a − b``，符号即结论；
    若差异为零或正负混杂，照实报告。

    **覆盖率口径**：配对对照的分母取两侧共同存在的采样位数 ``n_paired``，
    以保证两组评价区完全一致；这与 ``error_summary`` 的全预定采样位口径不同，
    报告中须注明（全口径覆盖率见 ``error_summary``）。

    参数
    ----
    results_a, results_b : 两组采集结果（如单视角 / 双视角）。
    label_a, label_b : 写进 ``labels`` 的显示名。
    cfg : 运行配置；``cfg.percentiles`` 必须含 P95。

    返回
    ----
    dict
        ``pairs``：逐配对的 ``n_paired``、两侧 coverage / P95 误差。
        ``overall``：拼接全部配对的 ``n_pairs``、coverage 与 delta、P95 与 delta。
        ``labels``：``{"a": label_a, "b": label_b}``。
        ``n_unpaired_a`` / ``n_unpaired_b``：只在单侧出现的 (object_id, pose_id)
        组数，单列以防数据静默丢失。
        ``note``：不预设优劣的说明。

    空输入（任一侧为空）返回空结构并标注 ``note="无数据"``。
    """
    _require_p95(cfg)
    labels = {"a": str(label_a), "b": str(label_b)}
    note = "配对对照结果，不预设优劣；若无差异须如实报告"
    empty_overall = {
        "n_pairs": 0,
        "coverage_a": float("nan"),
        "coverage_b": float("nan"),
        "delta_coverage": float("nan"),
        "e_n_abs_p95_a_mm": float("nan"),
        "e_n_abs_p95_b_mm": float("nan"),
        "delta_e_n_abs_p95_mm": float("nan"),
        "angle_p95_a_deg": float("nan"),
        "angle_p95_b_deg": float("nan"),
        "delta_angle_p95_deg": float("nan"),
    }
    if not results_a or not results_b:
        return {
            "pairs": [],
            "overall": empty_overall,
            "labels": labels,
            "n_unpaired_a": len(results_a),
            "n_unpaired_b": len(results_b),
            "note": NOTE_EMPTY,
        }

    def group(results: Sequence[SampleResult]) -> dict[tuple[str, Any], list[SampleResult]]:
        out: dict[tuple[str, Any], list[SampleResult]] = defaultdict(list)
        for r in results:
            out[(r.object_id, r.pose_id)].append(r)
        return out

    ga = group(results_a)
    gb = group(results_b)
    keys = sorted(set(ga) & set(gb), key=lambda k: (str(k[0]), str(k[1])))

    pairs: list[dict] = []
    sum_paired = 0
    sum_valid_a = 0
    sum_valid_b = 0
    all_en_a: list[float] = []
    all_en_b: list[float] = []
    all_ang_a: list[float] = []
    all_ang_b: list[float] = []

    for key in keys:
        ta = _paired_side(ga[key])
        tb = _paired_side(gb[key])
        common = sorted(set(ta) & set(tb))
        n_paired = len(common)
        valid_a = sum(1 for p in common if ta[p]["valid"])
        valid_b = sum(1 for p in common if tb[p]["valid"])
        en_a = [x for p in common for x in ta[p]["e_n"]]
        en_b = [x for p in common for x in tb[p]["e_n"]]
        ang_a = [x for p in common for x in ta[p]["angle"]]
        ang_b = [x for p in common for x in tb[p]["angle"]]

        pairs.append({
            "object_id": key[0],
            "pose_id": key[1],
            "n_paired": n_paired,
            "coverage_a": float(valid_a / n_paired) if n_paired else float("nan"),
            "coverage_b": float(valid_b / n_paired) if n_paired else float("nan"),
            "e_n_abs_p95_a_mm": _p95(np.abs(en_a)) if en_a else float("nan"),
            "e_n_abs_p95_b_mm": _p95(np.abs(en_b)) if en_b else float("nan"),
            "angle_p95_a_deg": _p95(ang_a),
            "angle_p95_b_deg": _p95(ang_b),
        })

        sum_paired += n_paired
        sum_valid_a += valid_a
        sum_valid_b += valid_b
        all_en_a.extend(en_a)
        all_en_b.extend(en_b)
        all_ang_a.extend(ang_a)
        all_ang_b.extend(ang_b)

    cov_a = float(sum_valid_a / sum_paired) if sum_paired else float("nan")
    cov_b = float(sum_valid_b / sum_paired) if sum_paired else float("nan")
    en_a_p95 = _p95(np.abs(all_en_a)) if all_en_a else float("nan")
    en_b_p95 = _p95(np.abs(all_en_b)) if all_en_b else float("nan")
    ang_a_p95 = _p95(all_ang_a)
    ang_b_p95 = _p95(all_ang_b)

    overall = {
        "n_pairs": len(pairs),
        "coverage_a": cov_a,
        "coverage_b": cov_b,
        "delta_coverage": cov_a - cov_b,
        "e_n_abs_p95_a_mm": en_a_p95,
        "e_n_abs_p95_b_mm": en_b_p95,
        "delta_e_n_abs_p95_mm": en_a_p95 - en_b_p95,
        "angle_p95_a_deg": ang_a_p95,
        "angle_p95_b_deg": ang_b_p95,
        "delta_angle_p95_deg": ang_a_p95 - ang_b_p95,
    }
    return {
        "pairs": pairs,
        "overall": overall,
        "labels": labels,
        "n_unpaired_a": len(set(ga) - set(gb)),
        "n_unpaired_b": len(set(gb) - set(ga)),
        "note": note,
    }

# ---------------------------------------------------------------- 申请书要求的三个统计


def coverage_dual(grid_results: Sequence[SampleResult],
                  path_results: Sequence[SampleResult] | None = None,
                  cfg: ProcessConfig | None = None) -> dict:
    """**两种覆盖率口径分别报告，不合并成一个数**（立项申请书 §二）。

    - 板面网格覆盖率：按固定网格的预定采样位算，用于评价区域整体覆盖；
    - 扫查线有效点比例：按沿路径的预定采样位算，对照一阶段 ≥ 90% 的指标。

    两者分母都含缺测，不剔除（草案 §4）。
    """
    cfg = cfg or ProcessConfig()
    target_line = 0.90

    def _one(results: Sequence[SampleResult]) -> dict:
        vals = []
        per = []
        for r in results:
            cov = r.coverage()
            vals.append(cov["coverage"])
            per.append({"acq_id": r.acq_id, "pose_id": r.pose_id,
                        "view_set": r.view_set, "n_samples": cov["n_samples"],
                        "n_valid": cov["n_valid"], "coverage": cov["coverage"]})
        if not vals:
            return {"n_results": 0, "coverage": float("nan"), "per_result": [], "note": NOTE_EMPTY}
        return {"n_results": len(vals), "coverage": float(np.mean(vals)),
                "coverage_min": float(np.min(vals)), "per_result": per}

    grid = _one(list(grid_results or []))
    line = _one(list(path_results or [])) if path_results is not None else None
    out: dict[str, Any] = {
        "board_grid": grid,
        "note": "两口径分别报告；分母均含缺测，不剔除，不得合成单个数",
    }
    if line is not None:
        out["scan_line"] = line
        out["scan_line_target"] = target_line
        out["scan_line_pass"] = bool(np.isfinite(line["coverage"])
                                       and line["coverage"] >= target_line)
    return out


def false_alarm_rate(items: list[dict], cfg: ProcessConfig, sigma_mm: float) -> dict:
    """**无凸起对照的误报率**（立项申请书 §二「检出限与法向精度」）。

    对照件与试样同材质、同表面处理，同工作距离与摆位；若在其上仍判出"凸起"，
    记一次误报。判据与 `detection_limit` 同口径（峰值 ≥ k·σ 且位置不越界）。
    """
    rule = {"k_sigma": float(cfg.repeat_k_sigma), "sigma_mm": float(sigma_mm)}
    if not items:
        return {"n_trials": 0, "n_false_alarm": 0, "false_alarm_rate": float("nan"),
                "rule": rule, "note": NOTE_EMPTY}

    n_fa = 0
    per_item = []
    for item in items:
        bump = item["bump"]
        cloud = np.asarray(item["cloud"], dtype=float)
        ref = item["ref"]
        d = np.asarray(ref.signed_distance(cloud), dtype=float)
        u, v = ref.to_uv(cloud)
        r = np.hypot(u - float(bump.x), v - float(bump.y))
        roi = (r <= max(3.0 * float(bump.sigma), 1.0)) & np.isfinite(d)
        peak = float(np.percentile(d[roi], C.METRIC_PERCENTILE)) if roi.any() else float("nan")
        fired = bool(np.isfinite(peak) and peak >= cfg.repeat_k_sigma * float(sigma_mm))
        n_fa += int(fired)
        per_item.append({"acq_id": item.get("acq_id", ""),
                         "pose_id": item.get("pose_id"), "peak_mm": peak,
                         "false_alarm": fired})
    n = len(items)
    return {"n_trials": n, "n_false_alarm": n_fa, "false_alarm_rate": n_fa / n,
            "per_item": per_item, "rule": rule,
            "note": "误报率按无凸起对照件统计；与检出限同一判据，不另设阈值"}


def failure_stats(results: Sequence[SampleResult], cfg: ProcessConfig) -> dict:
    """**失败判据统计**（立项申请书 §三）：单次有效点比例 < 40% 记失败，可补采一次。"""
    thr = float(cfg.min_valid_ratio)
    failed = []
    for r in results:
        ratio = getattr(r, "cloud_valid_ratio", float("nan"))
        if np.isfinite(ratio) and ratio < thr:
            failed.append({"acq_id": r.acq_id, "pose_id": r.pose_id,
                           "valid_ratio": float(ratio)})
    n = len(results)
    return {"n_results": n, "threshold": thr, "n_failed": len(failed),
            "failed": failed,
            "note": "首次失败计入该档尝试次数，补采结果单列；本结构只做计数，不自动补采"}


# ---------------------------------------------------------------- 三规则判定差异


def _rule_p95(values: np.ndarray) -> float:
    """按 NumPy 默认线性插值算 P95，保留有正权重的正无穷。"""
    rank = (values.size - 1) * (C.METRIC_PERCENTILE / 100.0)
    lo, hi = int(np.floor(rank)), int(np.ceil(rank))
    ordered = np.partition(values, (lo, hi))
    upper = float(ordered[hi])
    if lo == hi or np.isposinf(upper):
        return upper
    lower = float(ordered[lo])
    weight = rank - lo
    if weight >= 0.5:
        return upper - (upper - lower) * (1.0 - weight)
    return lower + (upper - lower) * weight


def _rule_stat(value: float, field: str, tol_mm: float) -> dict:
    """给出判定及超差量，无法量化的无穷统计量落为 NA。"""
    unbounded = bool(np.isposinf(value))
    return {
        field: C.NA if unbounded else value,
        "pass": value <= tol_mm,
        "excess_mm": C.NA if unbounded else max(value - tol_mm, 0.0),
        "unbounded": unbounded,
    }


def _rule_segments(result: SampleResult, cfg: ProcessConfig, segment_mm: float
                   ) -> tuple[float, list[slice]]:
    """按点号排序后的序号切段，网格在每个固定 u 的行首重新起段。"""
    n = result.n_samples
    mode = result.meta.get("mode")
    roi = result.meta.get("roi")
    is_grid = mode != "path" and (mode == "grid" or roi is not None or result.grid is not None)
    default_step = cfg.grid_step_mm if is_grid else cfg.path_step_mm
    step_mm = float(result.meta.get("step_mm", default_step))
    if not np.isfinite(step_mm) or step_mm <= 0:
        raise ValueError(f"采集 {result.acq_id!r} 的标称 step_mm 必须为有限正数")

    row_size = n
    if is_grid:
        row_size = int((roi or {}).get("n_v", 0))
        if row_size <= 0 or n % row_size:
            raise ValueError(f"采集 {result.acq_id!r} 的网格行宽 roi.n_v 与采样数不匹配")
    if segment_mm <= step_mm:
        return step_mm, [slice(i, i + 1) for i in range(n)]
    # 行内序号 × 标称点距；微量舍入误差不得将边界点划入前一段。
    row_index = np.arange(n) % row_size
    bin_index = np.floor(row_index * (step_mm / segment_mm) + 1e-12)
    cuts = np.flatnonzero((row_index[1:] == 0) | (np.diff(bin_index) != 0)) + 1
    edges = [0, *cuts.tolist(), n]
    return step_mm, [slice(a, b) for a, b in zip(edges, edges[1:])]


def _judge_rules(point_ids: np.ndarray, errors: np.ndarray, missing: np.ndarray,
                 sections: list[slice], tol_mm: float, na_policy: str) -> dict:
    """使用同一批预定采样位计算一种缺测口径。"""
    values = np.where(missing, tol_mm if na_policy == "at_tolerance" else np.inf, errors)
    overall = _rule_stat(_rule_p95(values), "p95_mm", tol_mm)
    # 常数序列直接取原值，以免求和舍入改变恰等于容差时的结论。
    max_value = float(values.max())
    mean = max_value
    if np.isfinite(max_value) and max_value != values.min():
        if max_value <= np.finfo(float).max / values.size:
            mean = float(values.mean())
        else:
            mean = float((values / max_value).mean()) * max_value
    average = _rule_stat(mean, "mean_abs_mm", tol_mm)

    segments = []
    for segment_id, section in enumerate(sections, 1):
        ids = point_ids[section]
        na = missing[section]
        measured = errors[section]
        over_tol = ~na & (measured > tol_mm)
        segments.append({
            "segment_id": segment_id,
            "point_id_start": int(ids[0]),
            "point_id_end": int(ids[-1]),
            "n": int(ids.size),
            "n_na": int(na.sum()),
            "point_ids_na": ids[na].tolist(),
            "point_ids_over_tol": ids[over_tol].tolist(),
            **_rule_stat(_rule_p95(values[section]), "p95_mm", tol_mm),
        })
    failed = [s for s in segments if not s["pass"]]
    segmented = {"pass": not failed, "n_segments": len(segments), "n_failed": len(failed)}

    def difference(kind: str, rule: str, stat: dict, field: str, locations: list[dict]) -> dict:
        return {
            "type": kind,
            "rule": rule,
            "statistic": field,
            "value_mm": stat[field],
            "excess_mm": stat["excess_mm"],
            "unbounded": stat["unbounded"],
            "locations": [{k: s[k] for k in (
                "segment_id", "point_id_start", "point_id_end",
                "point_ids_na", "point_ids_over_tol",
            )} for s in locations],
        }

    disagreements = []
    if overall["pass"]:
        disagreements.extend(difference("漏放", "segmented", s, "p95_mm", [s]) for s in failed)
    # 整体与平均都在全序列判定；同时提供超差或严格缺测点所在段供查阅。
    locations = [s for s in segments if s["point_ids_over_tol"]
                 or (na_policy == "fail" and s["n_na"])]
    if not overall["pass"] and segmented["pass"]:
        disagreements.append(difference("误拦", "overall", overall, "p95_mm", locations))
    if average["pass"] != overall["pass"]:
        rule = "overall" if average["pass"] else "average"
        stat, field = (overall, "p95_mm") if average["pass"] else (average, "mean_abs_mm")
        disagreements.append(difference("平均与整体不一致", rule, stat, field, locations))
    return {
        "rules": {"overall": overall, "average": average, "segmented": segmented},
        "segments": segments,
        "disagreements": disagreements,
    }


def rule_disagreement(results: Sequence[SampleResult], cfg: ProcessConfig, *,
                      error_field: str = "e_3d_mm") -> dict:
    """逐条采集对照整体 P95、平均绝对误差与逐段 P95（立项申请书 §三）。

    默认用三维位置误差模长 ``e_3d_mm``，也可指定沿真值法向的 ``|e_n_mm|``。
    三条规则均按小于等于容差判通过，分段要求每段都通过。采样位按点号排序，
    用序号和标称步长切分固定长度段，保留末段。平板网格在每行重新起段。
    容差与分段长度取自配置，摸底后冻结，改一次要在报告里说明。

    分母是 ``n_samples``。两种缺测口径均返回：``at_tolerance`` 以容差纳入，
    ``fail`` 以正无穷纳入。统计量无穷时写 ``NA``，并标记 ``unbounded``。
    ``by_na_policy`` 给每条采集的判定、分段和分歧，``na_comparison`` 逐条逐规则
    标记翻转。漏放与误拦是规则间的相对标签。全缺测单列状态，空输入报错。
    """
    if error_field not in ("e_3d_mm", "e_n_mm"):
        raise ValueError("error_field 必须为 'e_3d_mm' 或 'e_n_mm'")
    tol_mm, segment_mm = float(cfg.rule_tol_mm), float(cfg.segment_mm)
    for field, value in (("rule_tol_mm", tol_mm), ("segment_mm", segment_mm)):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{field} 必须为有限正数")
    _require_p95(cfg)
    if not results:
        raise ValueError("三规则判定没有采集结果")

    policies = {name: {"na_policy": name, "per_result": []}
                for name in ("at_tolerance", "fail")}
    comparisons = []
    for result in results:
        n = result.n_samples
        if n == 0:
            raise ValueError(f"采集 {result.acq_id!r} 没有预定采样位")
        step_mm, sections = _rule_segments(result, cfg, segment_mm)
        ids = np.asarray(result.attrs.point_id, dtype=int)
        order = np.argsort(ids)
        point_ids = ids[order]
        if np.any(point_ids[1:] == point_ids[:-1]):
            raise ValueError(f"采集 {result.acq_id!r} 的 point_id 重复")

        error_set = result.errors()
        errors = np.abs(getattr(error_set, error_field))[order]
        missing = (~(result.valid_mask & error_set.mask))[order] | ~np.isfinite(errors)
        n_na = int(missing.sum())
        identity = {"acq_id": result.acq_id, "object_id": result.object_id,
                    "pose_id": result.pose_id, "view_set": result.view_set,
                    "path_id": result.meta.get("path_id", cfg.path_id)}
        sample = {**identity, "step_mm": step_mm, "n_samples": n, "n_na": n_na,
                  "point_id_start": int(point_ids[0]), "point_id_end": int(point_ids[-1]),
                  "data_status": "all_missing" if n_na == n else "ok"}
        for policy, group in policies.items():
            judged = _judge_rules(point_ids, errors, missing, sections, tol_mm, policy)
            group["per_result"].append({**sample, **judged})

        at_tolerance = policies["at_tolerance"]["per_result"][-1]["rules"]
        fail = policies["fail"]["per_result"][-1]["rules"]
        rules = {
            name: {"at_tolerance": rule["pass"], "fail": fail[name]["pass"],
                   "flipped": rule["pass"] != fail[name]["pass"]}
            for name, rule in at_tolerance.items()
        }
        comparisons.append({**identity, "rules": rules,
                            "flipped": any(rule["flipped"] for rule in rules.values())})

    for group in policies.values():
        evaluated = group["per_result"]
        group["n_results_with_disagreement"] = sum(bool(r["disagreements"]) for r in evaluated)
        group["n_disagreements"] = sum(len(r["disagreements"]) for r in evaluated)
        group["has_disagreement"] = bool(group["n_disagreements"])
    n_flipped = sum(c["flipped"] for c in comparisons)
    n_at_tolerance = policies["at_tolerance"]["n_results_with_disagreement"]
    n_fail = policies["fail"]["n_results_with_disagreement"]
    n_results = len(comparisons)
    return {
        "error_field": error_field, "rule_tol_mm": tol_mm, "segment_mm": segment_mm,
        "n_results": n_results,
        "n_samples": sum(r["n_samples"] for r in policies["fail"]["per_result"]),
        "n_na": sum(r["n_na"] for r in policies["fail"]["per_result"]),
        "by_na_policy": policies,
        "na_comparison": {"flipped": bool(n_flipped), "n_results_flipped": n_flipped,
                          "per_result": comparisons},
        "conclusion": (f"共 {n_results} 条采样结果，缺测按容差计时有 {n_at_tolerance} 条出现规则分歧，"
                       f"按必超差计时有 {n_fail} 条出现规则分歧，两口径之间有 {n_flipped} 条"
                       "结果的规则结论发生翻转，分歧位置见采集编号、段号及点号记录。"),
    }


# ---------------------------------------------------------------- 曲率系统偏差标定


def curvature_bias_calibration(
    results_by_radius: dict[float, Sequence[SampleResult]],
    *,
    nominal_radius_mm: float | None = None,
) -> dict[str, Any]:
    """汇总已知曲面参考件在多档球邻域半径（5 / 10 / 20 mm）下的平面拟合系统偏差。

    大邻域平面拟合会把曲面弯曲吸收进残差，
    引入系统性的法向高度内缩偏置（弦高效应）与 fit_rmse 上升，
    该函数把各半径下的系统偏置与随机散布分离汇总，供 Σ_bias(κ, r) 查表使用。
    """
    rows: list[dict[str, Any]] = []
    for r_mm in sorted(results_by_radius):
        rs = list(results_by_radius[r_mm])
        if not rs:
            rows.append({"radius_mm": float(r_mm), "n_results": 0, "note": NOTE_EMPTY})
            continue
        e_n_list, ang_list, rmse_list, nsig_list = [], [], [], []
        n_total, n_valid = 0, 0
        for res in rs:
            n_total += res.n_samples
            n_valid += int(res.valid_mask.sum())
            err = res.errors()
            if len(err):
                e_n_list.append(err.e_n_mm[err.mask])
                ang_list.append(err.angle_deg[err.mask])
                rmse_list.append(res.attrs.fit_rmse_mm[err.mask])
                nsig = np.where(np.isfinite(res.attrs.n_sigma_deg[err.mask]),
                                res.attrs.n_sigma_deg[err.mask],
                                res.attrs.n_sigma_pca_deg[err.mask])
                nsig_list.append(nsig)
        en = _finite(np.concatenate(e_n_list)) if e_n_list else np.zeros(0)
        ang = _finite(np.concatenate(ang_list)) if ang_list else np.zeros(0)
        rm = _finite(np.concatenate(rmse_list)) if rmse_list else np.zeros(0)
        ns = _finite(np.concatenate(nsig_list)) if nsig_list else np.zeros(0)

        # 理论柱面弦高参考（半弦长 r，半径 R，局部平面过均匀圆盘的几何均值偏差量级 ≈ r² / (4R)）
        sagitta_ref = (float(r_mm) ** 2 / (4.0 * float(nominal_radius_mm))
                       if (nominal_radius_mm is not None and nominal_radius_mm > 0) else None)
        rows.append({
            "radius_mm": float(r_mm),
            "n_results": len(rs),
            "n_samples": int(n_total),
            "n_valid": int(n_valid),
            "coverage": float(n_valid / n_total) if n_total else 0.0,
            "n_eval": int(en.size),
            "e_n_bias_mean_mm": float(np.mean(en)) if en.size else float("nan"),
            "e_n_bias_median_mm": _median(en),
            "e_n_abs_p95_mm": _p95(np.abs(en)),
            "e_n_std_mm": _std(en),
            "angle_median_deg": _median(ang),
            "angle_p95_deg": _p95(ang),
            "fit_rmse_median_mm": _median(rm),
            "n_sigma_median_deg": _median(ns),
            "cylinder_mean_sagitta_ref_mm": sagitta_ref,
        })

    return {
        "nominal_radius_mm": float(nominal_radius_mm) if nominal_radius_mm is not None else None,
        "nominal_curvature_1_per_m": (1000.0 / float(nominal_radius_mm)
                                      if (nominal_radius_mm is not None and nominal_radius_mm > 0) else None),
        "by_radius": rows,
        "note": "e_n_bias_* 为有符号系统偏置（圆柱外凸面局部平面拟合典型为负值，即向圆心内缩）",
    }


