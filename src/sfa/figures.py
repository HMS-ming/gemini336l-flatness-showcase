"""图件输出：偏差图、缺测图、分层收益、重复性、不确定度校核等。

本模块只消费已经算好的结构——``GridMap``、``PointAttributes``、``SampleResult``
以及 metrics 输出的纯 dict——不 import metrics，也不重新定义任何统计口径。
所有函数对空数据、全缺测和单档数据都退化为"无数据"空图，不抛异常。

默认输出为 PNG（300 dpi），并在 ``synthetic=True`` 时于图底加统一脚注，
避免合成自测图被误当作实验结果引用。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np

import matplotlib

matplotlib.use("Agg")  # 必须在 import pyplot 之前，保证无显示环境下可出图

import matplotlib.pyplot as plt
from matplotlib import colormaps, font_manager, rcParams
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

from .surface import GridMap, PointAttributes

SYNTHETIC_NOTE = "合成数据（自测用），非实验结果"

# 中文字体候选，按优先级排列；找不到任何一个时退回 DejaVu 并在图上提示
_CJK_CANDIDATES = ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC")
_FALLBACK_NOTE = "CJK font not found; Chinese labels may not render correctly."

_CJK_FONT: str | None = None
_SETUP_DONE = False

_PCT = FuncFormatter(lambda v, _pos: f"{v * 100:.0f}%")


# ---------------------------------------------------------------- 基础设施


def setup_matplotlib() -> None:
    """设置 Agg 后端、中文字体、负号与出图 dpi（幂等）。

    若候选中文字体一个都不可用，则退回 DejaVu Sans 并置模块级 ``_CJK_FONT``
    为 ``None``，后续每张图会额外加一行英文提示，不抛异常。
    """
    global _CJK_FONT, _SETUP_DONE

    matplotlib.use("Agg")
    if not _SETUP_DONE:
        for name in _CJK_CANDIDATES:
            try:
                font_manager.findfont(
                    font_manager.FontProperties(family=name), fallback_to_default=False
                )
            except Exception:
                continue
            _CJK_FONT = name
            break
        _SETUP_DONE = True

    if _CJK_FONT:
        rcParams["font.sans-serif"] = list(_CJK_CANDIDATES) + ["DejaVu Sans"]
    else:
        rcParams["font.sans-serif"] = ["DejaVu Sans"]
    rcParams["axes.unicode_minus"] = False
    rcParams["figure.dpi"] = 120
    rcParams["savefig.dpi"] = 300
    rcParams["savefig.facecolor"] = "white"


def _ensure_setup() -> None:
    if not _SETUP_DONE:
        setup_matplotlib()


def save_figure(fig, path) -> Path:
    """保存图片并关闭 figure。自动建父目录，返回真实写入的 Path。"""
    p = Path(path)
    if p.suffix == "":
        p = p.with_suffix(".png")
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def _finish(fig, path, synthetic: bool, notes: Iterable[str] = ()) -> Path:
    """统一收尾：紧凑布局、缺字提示、合成数据脚注，然后保存。"""
    try:
        fig.tight_layout()
    except Exception:
        pass

    notes = [n for n in notes if n]
    if _CJK_FONT is None:
        notes.append(_FALLBACK_NOTE)
    if notes:
        fig.text(0.01, -0.015, "；".join(notes), ha="left", va="top",
                 fontsize=7, color="0.45", transform=fig.transFigure)
    if synthetic:
        fig.text(0.99, -0.015, SYNTHETIC_NOTE, ha="right", va="top",
                 fontsize=7, color="0.45", transform=fig.transFigure)
    return save_figure(fig, path)


def _no_data_figure(path, title: str, synthetic: bool, message: str = "没有可绘制的数据") -> Path:
    """空图兜底：画一张带提示文字的空图并返回路径。"""
    _ensure_setup()
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    for y in np.linspace(0.1, 0.9, 9):
        ax.axhline(y, color="0.90", lw=0.8, zorder=0)
    ax.text(0.5, 0.56, "无数据", ha="center", va="center", fontsize=18, color="0.35")
    ax.text(0.5, 0.43, message, ha="center", va="center", fontsize=10, color="0.45")
    ax.set_title(title)
    return _finish(fig, path, synthetic)


def _f(x: Any) -> float:
    """转 float，非数值 / None / nan / inf 一律返回 nan。"""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v if np.isfinite(v) else float("nan")


def _finite(a) -> np.ndarray:
    arr = np.asarray(a, dtype=float).ravel()
    return arr[np.isfinite(arr)]


def _coverage_to_percent(cov: np.ndarray) -> np.ndarray:
    """覆盖率既可能是 0–1 也可能是 0–100，统一换算为百分数并保留缺测。"""
    c = np.asarray(cov, dtype=float).copy()
    fin = c[np.isfinite(c)]
    if fin.size and float(np.max(fin)) <= 1.5:
        c = c * 100.0
    return c


def _safe_cmap(name: str):
    """取色图并把缺测值设为透明（露出浅灰底色），兼容新旧 matplotlib。"""
    try:
        base = colormaps[name]
    except Exception:
        base = colormaps["RdBu_r"]
    try:
        return base.with_extremes(bad=(0.0, 0.0, 0.0, 0.0))
    except AttributeError:  # 老版本兜底
        cm = base.copy()
        cm.set_bad((0.0, 0.0, 0.0, 0.0))
        return cm


# ---------------------------------------------------------------- 偏差图


def plot_deviation_map(grid: GridMap, path, *, title: str = "有符号偏差图", unit: str = "mm",
                       vlim: tuple[float, float] | None = None,
                       synthetic: bool = True, cmap: str = "RdBu_r") -> Path:
    """有符号偏差热图：x=u(mm)、y=v(mm)，色标以 0 为中心。

    ``value`` 形状为 ``(nu, nv)``，传给 pcolormesh 前转置。缺测格（nan）
    不填色，由深灰底色加斜线衬托，避免与接近 0 的白色混淆，并在图例与脚注中说明。
    """
    _ensure_setup()
    if grid is None:
        return _no_data_figure(path, title, synthetic, "未提供网格数据")

    value = np.asarray(grid.value, dtype=float)
    if value.size == 0:
        return _no_data_figure(path, title, synthetic, "网格为空")
    finite = value[np.isfinite(value)]
    if finite.size == 0:
        return _no_data_figure(path, title, synthetic, "网格内全部缺测，无有效偏差值")

    if vlim is not None:
        try:
            vmin, vmax = float(vlim[0]), float(vlim[1])
        except (TypeError, ValueError, IndexError):
            vmin = vmax = float("nan")
        if not (np.isfinite(vmin) and np.isfinite(vmax)) or vmin == vmax:
            vlim = None
        elif vmin > vmax:
            vmin, vmax = vmax, vmin
    if vlim is None:
        span = float(np.max(np.abs(finite)))
        span = span if span > 0 else 1.0
        vmin, vmax = -span, span
    else:
        vmin, vmax = float(vlim[0]), float(vlim[1])
        if vmin > vmax:
            vmin, vmax = vmax, vmin

    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    cm = _safe_cmap(cmap)
    ax.set_facecolor("#2b313c")
    mesh = ax.pcolormesh(grid.u_edges, grid.v_edges, value.T, cmap=cm,
                         vmin=vmin, vmax=vmax, shading="flat")
    n_missing = int(np.isnan(value).sum())
    if n_missing:
        missing_mask = np.ma.masked_where(~np.isnan(value), np.ones_like(value))
        ax.pcolor(grid.u_edges, grid.v_edges, missing_mask.T,
                  facecolor="none", edgecolor="#8b95a5", hatch="///", linewidth=0.0)
        ax.legend(
            handles=[Patch(facecolor="#2b313c", edgecolor="#8b95a5", hatch="///",
                           label=f"缺测格 ({n_missing})")],
            loc="upper right", fontsize=8, framealpha=0.92,
        )
    cb = fig.colorbar(mesh, ax=ax)
    cb.set_label(f"有符号偏差（{unit}）")
    ax.set_xlabel("u (mm)")
    ax.set_ylabel("v (mm)")
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title)

    notes = [f"色标范围 [{vmin:.2f}, {vmax:.2f}] {unit}"]
    if n_missing:
        notes.insert(0, f"深灰斜线格为缺测格（{n_missing} 格无有效点）")
    return _finish(fig, path, synthetic, notes)


# ---------------------------------------------------------------- 缺测图


def plot_missing_map(grid: GridMap, path, *, title: str = "缺测分布图",
                     synthetic: bool = True) -> Path:
    """缺测二值图：有效格浅灰、缺测格红色，标题写明网格填充率。"""
    _ensure_setup()
    if grid is None:
        return _no_data_figure(path, title, synthetic, "未提供网格数据")

    valid = np.asarray(grid.valid, dtype=bool)
    if valid.size == 0:
        return _no_data_figure(path, title, synthetic, "网格为空")

    data = np.where(valid, 0.0, 1.0)
    cmap = ListedColormap(["#f2f2f2", "#d62728"])
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    ax.pcolormesh(grid.u_edges, grid.v_edges, data.T, cmap=cmap,
                  vmin=-0.5, vmax=1.5, shading="flat")
    n_valid = int(valid.sum())
    n_total = int(valid.size)
    handles = [
        Patch(facecolor="#f2f2f2", edgecolor="0.55", label=f"有效格 {n_valid}"),
        Patch(facecolor="#d62728", edgecolor="none", label=f"缺测格 {n_total - n_valid}"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.9)
    ax.set_xlabel("u (mm)")
    ax.set_ylabel("v (mm)")
    ax.set_aspect("equal", adjustable="box")
    ratio = float(grid.fill_ratio) * 100.0
    ax.set_title(f"{title}：网格填充率 {ratio:.1f}%")
    return _finish(fig, path, synthetic)


# ---------------------------------------------------------------- 分层收益


def _bin_label(b: dict, i: int) -> str:
    name = b.get("name")
    if name not in (None, ""):
        return str(name)
    rng = b.get("range")
    if isinstance(rng, (list, tuple)) and len(rng) == 2:
        return f"{_f(rng[0]):g}-{_f(rng[1]):g}"
    if rng not in (None, ""):
        return str(rng)
    return f"档{i + 1}"


def plot_layered_benefit(layered: dict, path, *, title: str = "按入射角分层的表现",
                         synthetic: bool = True) -> Path:
    """入射角分层收益：上子图覆盖率与 |e_n| P95（双 y 轴），下子图角度 P95 与样本数。"""
    _ensure_setup()
    bins = [b for b in ((layered or {}).get("bins") or []) if isinstance(b, dict)]
    if not bins:
        return _no_data_figure(path, title, synthetic, "没有分层统计结果")

    labels = [_bin_label(b, i) for i, b in enumerate(bins)]
    x = np.arange(len(bins), dtype=float)
    cov = _coverage_to_percent([_f(b.get("coverage")) for b in bins])
    p95 = np.array([_f(b.get("e_n_abs_p95_mm")) for b in bins], dtype=float)
    ang = np.array([_f(b.get("angle_p95_deg")) for b in bins], dtype=float)
    n = np.array([_f(b.get("n")) for b in bins], dtype=float)

    if not any(np.isfinite(a).any() for a in (cov, p95, ang, n)):
        return _no_data_figure(path, title, synthetic, "分层字段全部缺测或为空")

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(8.4, 7.4), sharex=True)
    width = 0.36

    # 上：覆盖率（左轴，%）+ |e_n| P95（右轴，mm）
    ax_top_r = ax_top.twinx()
    ax_top.bar(x - width / 2, cov, width, color="#4c72b0", label="覆盖率（左轴，%）")
    ax_top_r.bar(x + width / 2, p95, width, color="#dd8452", label="|e_n| P95（右轴，mm）")
    ax_top.set_ylabel("覆盖率（%）")
    ax_top_r.set_ylabel("|e_n| P95（mm）")
    ax_top.set_ylim(0.0, 105.0)
    fin_p95 = p95[np.isfinite(p95)]
    ax_top_r.set_ylim(0.0, max(float(fin_p95.max()) * 1.25, 1.0) if fin_p95.size else 1.0)
    ax_top.set_title("覆盖率与位置误差")
    ax_top.tick_params(labelbottom=False)
    h1, l1 = ax_top.get_legend_handles_labels()
    h2, l2 = ax_top_r.get_legend_handles_labels()
    ax_top.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)

    # 下：角度 P95（左轴，°）+ 样本点数（右轴）
    ax_bot_r = ax_bot.twinx()
    ax_bot.bar(x - width / 2, ang, width, color="#55a868", label="角度 P95（左轴，°）")
    ax_bot_r.plot(x + width / 2, n, "s--", color="#8172b3", lw=1.2, markersize=7,
                  label="样本点数 n（右轴）")
    ax_bot.set_ylabel("角度 P95（°）")
    ax_bot_r.set_ylabel("样本点数 n")
    fin_ang = ang[np.isfinite(ang)]
    ax_bot.set_ylim(0.0, max(float(fin_ang.max()) * 1.25, 1.0) if fin_ang.size else 1.0)
    fin_n = n[np.isfinite(n)]
    ax_bot_r.set_ylim(0.0, max(float(fin_n.max()) * 1.25, 1.0) if fin_n.size else 1.0)
    ax_bot.set_title("法向角误差与样本量")
    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels(labels)
    ax_bot.set_xlabel("入射角区间（°）")
    h3, l3 = ax_bot.get_legend_handles_labels()
    h4, l4 = ax_bot_r.get_legend_handles_labels()
    ax_bot.legend(h3 + h4, l3 + l4, loc="upper right", fontsize=8)

    fig.suptitle(title)
    return _finish(fig, path, synthetic)


# ---------------------------------------------------------------- 重复性


def plot_repeatability(repeat: dict, path, *, title: str = "重复测量波动",
                       synthetic: bool = True) -> Path:
    """按对象/摆位分组，画 σ 中位数与 P95 的成对柱状图。"""
    _ensure_setup()
    groups = [g for g in ((repeat or {}).get("groups") or []) if isinstance(g, dict)]
    if not groups:
        return _no_data_figure(path, title, synthetic, "没有重复性统计结果")

    labels: list[str] = []
    for i, g in enumerate(groups):
        obj = str(g.get("object_id") or f"对象{i + 1}")
        pose = g.get("pose_id")
        lab = f"{obj}/P{pose}" if pose is not None else obj
        view = g.get("view_set")
        if view not in (None, ""):
            lab = f"{lab}·{view}"
        labels.append(lab)

    med = np.array([_f(g.get("sigma_mm_median")) for g in groups], dtype=float)
    p95 = np.array([_f(g.get("sigma_mm_p95")) for g in groups], dtype=float)
    if not (np.isfinite(med).any() or np.isfinite(p95).any()):
        return _no_data_figure(path, title, synthetic, "σ 字段全部缺测或为空")

    x = np.arange(len(groups), dtype=float)
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.bar(x - width / 2, med, width, color="#4c72b0", label="σ 中位数")
    ax.bar(x + width / 2, p95, width, color="#dd8452", label="σ P95")
    fin = np.concatenate([med[np.isfinite(med)], p95[np.isfinite(p95)]])
    ax.set_ylim(0.0, max(float(fin.max()) * 1.25, 1e-3) if fin.size else 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20 if len(labels) > 4 else 0,
                       ha="right" if len(labels) > 4 else "center")
    ax.set_xlabel("对象 / 摆位")
    ax.set_ylabel("波动 σ（mm）")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    return _finish(fig, path, synthetic)


# ---------------------------------------------------------------- 法向不确定度


def plot_normal_uncertainty(attrs_list: list, path, *, title: str = "法向角不确定度：两路估计的校核",
                            synthetic: bool = True) -> Path:
    """bootstrap 与 PCA 一阶两路 σ 的一致性散点图（单位均为度），叠加 1:1 线。

    只保留 ``valid_flag == 1`` 且两路都有限的点；超过 3000 点时确定性降采样。
    """
    _ensure_setup()
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for attrs in attrs_list or []:
        if attrs is None:
            continue
        try:
            valid = np.asarray(attrs.valid_flag) == 1
            x = np.asarray(attrs.n_sigma_pca_deg, dtype=float).ravel()
            y = np.asarray(attrs.n_sigma_deg, dtype=float).ravel()
        except (AttributeError, TypeError):
            continue
        m = min(len(valid), len(x), len(y))
        if m == 0:
            continue
        keep = valid[:m] & np.isfinite(x[:m]) & np.isfinite(y[:m])
        xs.append(x[:m][keep])
        ys.append(y[:m][keep])

    if xs:
        x_all = np.concatenate(xs)
        y_all = np.concatenate(ys)
    else:
        x_all = y_all = np.empty(0)

    if x_all.size == 0:
        return _no_data_figure(path, title, synthetic, "没有 valid_flag=1 且两路估计均有效的点")

    n_total = int(x_all.size)
    if n_total > 3000:
        idx = np.random.default_rng(0).choice(n_total, 3000, replace=False)
        idx.sort()
        x_plot, y_plot = x_all[idx], y_all[idx]
    else:
        x_plot, y_plot = x_all, y_all

    hi = float(np.percentile(np.concatenate([x_plot, y_plot]), 99.5))
    if not np.isfinite(hi) or hi <= 0:
        hi = float(np.max(np.concatenate([x_plot, y_plot])))
    if not np.isfinite(hi) or hi <= 0:
        hi = 1.0
    hi *= 1.08

    fig, ax = plt.subplots(figsize=(6.4, 5.8))
    ax.scatter(x_plot, y_plot, s=12, alpha=0.45, color="#4c72b0", edgecolors="none",
               label=f"有效点 N={n_total}（绘制 {x_plot.size} 点，单位 °）")
    ax.plot([0.0, hi], [0.0, hi], ls="--", lw=1.2, color="#d62728", label="1:1 参考线")
    ax.set_xlim(0.0, hi)
    ax.set_ylim(0.0, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("PCA 一阶法向不确定度（°）")
    ax.set_ylabel("bootstrap 法向不确定度（°）")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8)
    return _finish(fig, path, synthetic)


# ---------------------------------------------------------------- 误差分布


def plot_error_hist(results: list, path, *, title: str = "表面位置与法向角误差分布",
                    synthetic: bool = True) -> Path:
    """|e_n| 与法向角误差的双面板直方图，含 95 分位竖线与数值标注。"""
    _ensure_setup()
    abs_en: list[np.ndarray] = []
    ang: list[np.ndarray] = []
    for r in results or []:
        if r is None:
            continue
        try:
            es = r.errors()
        except Exception:
            continue
        e = np.asarray(getattr(es, "e_n_mm", []), dtype=float).ravel()
        a = np.asarray(getattr(es, "angle_deg", []), dtype=float).ravel()
        abs_en.append(np.abs(_finite(e)))
        ang.append(_finite(a))

    e_all = np.concatenate(abs_en) if abs_en else np.empty(0)
    a_all = np.concatenate(ang) if ang else np.empty(0)
    if e_all.size == 0 and a_all.size == 0:
        return _no_data_figure(path, title, synthetic, "所有采集均无有效估计点")

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10.0, 4.4))

    if e_all.size:
        ax_l.hist(e_all, bins=30, color="#4c72b0", edgecolor="white")
        p95 = float(np.percentile(e_all, 95))
        ax_l.axvline(p95, ls="--", lw=1.2, color="#d62728")
        ax_l.annotate(f"P95 = {p95:.2f} mm", xy=(p95, 0.0), xytext=(0.97, 0.92),
                      textcoords="axes fraction", ha="right", va="top",
                      fontsize=9, color="#d62728")
        ax_l.set_title(f"|e_n| 分布（N={e_all.size}）")
        ax_l.set_xlabel("|e_n|（mm）")
        ax_l.set_ylabel("采样位数")
    else:
        ax_l.text(0.5, 0.5, "无数据", ha="center", va="center",
                  transform=ax_l.transAxes, fontsize=14, color="0.45")
        ax_l.set_title("|e_n| 分布（N=0）")
        ax_l.set_xlabel("|e_n|（mm）")

    if a_all.size:
        ax_r.hist(a_all, bins=30, color="#55a868", edgecolor="white")
        p95a = float(np.percentile(a_all, 95))
        ax_r.axvline(p95a, ls="--", lw=1.2, color="#d62728")
        ax_r.annotate(f"P95 = {p95a:.2f}°", xy=(p95a, 0.0), xytext=(0.97, 0.92),
                      textcoords="axes fraction", ha="right", va="top",
                      fontsize=9, color="#d62728")
        ax_r.set_title(f"法向角误差分布（N={a_all.size}）")
        ax_r.set_xlabel("角度误差（°）")
        ax_r.set_ylabel("采样位数")
    else:
        ax_r.text(0.5, 0.5, "无数据", ha="center", va="center",
                  transform=ax_r.transAxes, fontsize=14, color="0.45")
        ax_r.set_title("法向角误差分布（N=0）")
        ax_r.set_xlabel("角度误差（°）")

    fig.suptitle(title)
    return _finish(fig, path, synthetic)


# ---------------------------------------------------------------- 检出限


def plot_detection(detection: dict, path, *, title: str = "凸起梯度检出率",
                   synthetic: bool = True) -> Path:
    """凸起高度—检出率曲线：实心点=稳定检出，空心点=未检出，标出检出限竖线。"""
    _ensure_setup()
    per = [p for p in ((detection or {}).get("per_class") or []) if isinstance(p, dict)]
    rows: list[tuple[float, float, str, bool]] = []
    for p in per:
        h = _f(p.get("h_mm"))
        rate = _f(p.get("detection_rate"))
        if not (np.isfinite(h) and np.isfinite(rate)):
            continue
        if rate > 1.5:  # 兼容百分数输入
            rate /= 100.0
        rate = float(np.clip(rate, 0.0, 1.0))
        flag = p.get("detected")
        detected = bool(flag) if flag is not None else rate >= 0.5
        label = str(p.get("label") or f"{h:g} mm")
        rows.append((h, rate, label, detected))

    if not rows:
        return _no_data_figure(path, title, synthetic, "没有可绘制的检出率数据")

    rows.sort(key=lambda t: t[0])
    hs = np.array([r[0] for r in rows], dtype=float)
    rates = np.array([r[1] for r in rows], dtype=float)
    detected = np.array([r[3] for r in rows], dtype=bool)

    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    ax.plot(hs, rates, color="0.60", lw=1.0, zorder=1)
    if detected.any():
        ax.scatter(hs[detected], rates[detected], s=52, color="#2ca02c",
                   edgecolors="white", linewidths=0.8, zorder=2,
                   label=f"检出（{int(detected.sum())} 档）")
    if (~detected).any():
        ax.scatter(hs[~detected], rates[~detected], s=52, facecolors="white",
                   edgecolors="#d62728", linewidths=1.4, zorder=2,
                   label=f"未检出（{int((~detected).sum())} 档）")

    limit = _f((detection or {}).get("detection_limit_mm"))
    if np.isfinite(limit):
        ax.axvline(limit, ls="--", lw=1.2, color="0.30",
                   label=f"检出限 {limit:g} mm")

    ax.set_xticks(hs)
    ax.set_xticklabels([f"{h:g}" for h in hs])
    ax.set_xlabel("凸起高度 h（mm）")
    ax.set_ylabel("检出率")
    ax.yaxis.set_major_formatter(_PCT)
    ax.set_ylim(-0.03, 1.05)
    span = float(hs.max() - hs.min())
    pad = 0.3 * span if span > 0 else max(0.5 * abs(float(hs[0])), 0.5)
    ax.set_xlim(float(hs.min()) - pad, float(hs.max()) + pad)
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, axis="y", color="0.90", lw=0.6)
    return _finish(fig, path, synthetic)


# ---------------------------------------------------------------- 半径敏感性


def plot_radius_sensitivity(rows: list[dict], path, *, title: str = "邻域半径对覆盖率与残差的影响",
                            synthetic: bool = True) -> Path:
    """双 y 轴折线：覆盖率（左轴，%）与 |e_n| P95（右轴，mm）随邻域半径变化。"""
    _ensure_setup()
    parsed: list[dict[str, float]] = []
    for r in rows or []:
        if not isinstance(r, dict):
            continue
        rad = _f(r.get("radius_mm"))
        cov = _f(r.get("coverage"))
        p95 = _f(r.get("e_n_abs_p95_mm"))
        if not np.isfinite(rad) or not (np.isfinite(cov) or np.isfinite(p95)):
            continue
        parsed.append({"radius_mm": rad, "coverage": cov, "e_n_abs_p95_mm": p95})

    if not parsed:
        return _no_data_figure(path, title, synthetic, "没有可绘制的半径敏感性数据")

    parsed.sort(key=lambda d: d["radius_mm"])
    radii = np.array([d["radius_mm"] for d in parsed], dtype=float)
    cov = _coverage_to_percent([d["coverage"] for d in parsed])
    p95 = np.array([d["e_n_abs_p95_mm"] for d in parsed], dtype=float)

    fig, ax_l = plt.subplots(figsize=(7.8, 4.8))
    ax_r = ax_l.twinx()
    l1 = ax_l.plot(radii, cov, "o-", color="#4c72b0", lw=1.6, markersize=6,
                   label="覆盖率（左轴，%）")
    l2 = ax_r.plot(radii, p95, "s--", color="#dd8452", lw=1.6, markersize=6,
                   label="|e_n| P95（右轴，mm）")
    ax_l.set_xlabel("邻域半径（mm）")
    ax_l.set_ylabel("覆盖率（%）")
    ax_r.set_ylabel("|e_n| P95（mm）")
    ax_l.set_ylim(0.0, 105.0)
    fin_p95 = p95[np.isfinite(p95)]
    ax_r.set_ylim(0.0, max(float(fin_p95.max()) * 1.25, 1e-3) if fin_p95.size else 1.0)
    ax_l.set_xticks(radii)
    ax_l.set_xticklabels([f"{r:g}" for r in radii])
    ax_l.set_title(title)
    handles = l1 + l2
    ax_l.legend(handles, [h.get_label() for h in handles], loc="best", fontsize=8)
    ax_l.grid(True, axis="y", color="0.90", lw=0.6)
    return _finish(fig, path, synthetic)
