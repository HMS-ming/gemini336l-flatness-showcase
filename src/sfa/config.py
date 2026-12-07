"""冻结口径与运行配置。

本模块集中放两类东西：

1. **已冻结的口径**（来自《一阶段规划_工作版》§0.3 与《数据定义与误差传递草案》
   §5、§7、§8）。这些值改一次要在报告里说明，不要在脚本里就地改：
   - 工作间隙 d = 45 mm
   - 邻域按**半径**取，5 / 10 / 20 mm 三档，不是按点数
   - 报告用 P95，预算内部用 1σ，两者不得混用
   - 名义区间按 1.96σ 构造（名义覆盖 0.95）
   - 入射角分层 <30° / 30–60° / >60°
2. **本实现可调的运行参数**（`ProcessConfig`），带默认值，可存 JSON，
   每次运行把实际使用的配置写进 outputs，保证可复算。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------- 冻结口径

#: 缺测位的统一空值记号；规范要求不得用空串、0 或 -1 代替。
NA = "NA"

#: 表 C `invalid_reason` 的允许取值（草案 §2 表 C）。
INVALID_REASONS: tuple[str, ...] = (
    "hole",            # 深度图无有效回波
    "too_few",         # 邻域点数不足
    "fit_rmse_exceed", # 邻域拟合残差超限
    "boundary",        # 落在评价区边界（邻域会被裁掉一半）
    "outlier",         # 剔除的离群点
)

#: 表 C `fit_type` 的允许取值。
FIT_TYPES: tuple[str, ...] = ("plane", "quadric")

#: 入射角分层口径（预实验方案 §4.2）：左闭右开，最后一档右闭到 180°。
INCIDENCE_BINS: tuple[tuple[float, float, str], ...] = (
    (0.0, 30.0, "<30"),
    (30.0, 60.0, "30-60"),
    (60.0, 180.0, ">60"),
)

#: 工作间隙，mm。规划书 §0.3 定死 45 mm；G6 复核后可改。
D_WORK_MM: float = 45.0

#: 邻域半径候选，mm。三档都要跑，报告覆盖率随 r 的变化（草案 §5 取舍一）。
RADII_MM: tuple[float, ...] = (5.0, 10.0, 20.0)

#: bootstrap 重采样次数（草案 §3 Step 3 建议 50）。
BOOTSTRAP_N: int = 50

#: 名义置信区间的构造参数：按 1.96σ 构造 95% 区间。
#: 注意：0.95 是**构造区间用的名义水平**，不是验收下限；验收下限见 COVERAGE_MIN。
Z_NOMINAL: float = 1.96

#: 覆盖率验收下限（草案 §4），与平均半宽上限同时成立。
COVERAGE_MIN: float = 0.88

#: 平均区间半宽上限，mm（草案 §4）。
INTERVAL_HALF_WIDTH_MAX_MM: float = 8.0

#: 指标置信水平：全部按 P95 表述（规划书 §7）。
METRIC_PERCENTILE: float = 95.0


# ---------------------------------------------------------------- 运行参数


@dataclass
class ProcessConfig:
    """一次处理实际使用的参数。默认值即当前讨论值，实测摸底后冻结。

    三规则的容差与分段长度摸底后冻结，改一次要在报告里说明。
    """

    # --- 邻域与拟合 ---
    radius_mm: float = 10.0                 # 主口径半径；5/20 mm 用于半径敏感性
    fit_type: str = "plane"                 # plane / quadric
    min_neighbors: int = 12                 # 少于该点数判 too_few
    fit_rmse_max_mm: float = 2.0            # 超过判 fit_rmse_exceed（摸底后冻结）
    boundary_margin_mm: float = 5.0         # 评价区外扩边界，避免边界点参与统计
    #: 邻域质心相对采样中心的偏移上限（与 radius_mm 之比）；None 关闭，>0 时超限判 boundary
    max_centroid_offset_ratio: float | None = None

    # --- 不确定度 ---
    bootstrap_n: int = BOOTSTRAP_N
    bootstrap_seed: int = 20270120          # 固定种子，保证可复算
    outlier_sigma: float = 3.0              # 邻域离群剔除的 sigma 倍数，0 表示不剔除

    # --- 采样网格（评价区）---
    #: 板面网格间距。申请书 §二要求 **5 mm 固定网格**；10 mm 只作快速预览。
    grid_step_mm: float = 5.0
    #: 代表扫查线的采样间距与路径编号（申请书 §五 交接要求）
    path_step_mm: float = 5.0
    path_id: str = "SCANLINE-1"
    #: 单次采集有效点比例低于该值记为失败（申请书 §三 失败判据）
    min_valid_ratio: float = 0.40
    grid_margin_mm: float = 20.0            # 评价区从参考件边缘内缩，避开边缘伪影

    # --- 重复性与检出限 ---
    repeat_k_sigma: float = 3.0             # 检出判据：峰值偏差 ≥ k·σ_plate
    detect_pos_tol_mm: float = 5.0          # 检出定位容差（位置正确）
    detect_height_tol_frac: float = 0.30    # 高度容差 = max(frac·h, min_mm)（仅作追溯列）
    detect_height_tol_min_mm: float = 0.5
    #: 检出判据里的**响应比**下限（测得峰高 / 标称高度）。邻域半径较大时，
    #: 曲面特征会被邻域拟合衰减（规范 §5 取舍一预告的曲率偏差），
    #: 因此不能要求峰高无偏；低于该响应比视为没测出来，而不是测得不准。
    detect_min_response: float = 0.40

    # --- 报告口径 ---
    percentiles: tuple[float, ...] = (50.0, 90.0, 95.0)
    incidence_bins: tuple[tuple[float, float, str], ...] = INCIDENCE_BINS

    # --- 参考面 ---
    #: "calibrated" 用已标定的理想平面/参考件位姿；"fitted" 用最小二乘拟合平面。
    #: 规范要求优先 calibrated；用 fitted 时报告一律写「相对于拟合平面」。
    reference_mode: str = "calibrated"

    # --- 元信息 ---
    note: str = ""

    # --- 三规则判定差异（讨论值）---
    rule_tol_mm: float = 2.0                # 整体、平均与分段共用的容差
    segment_mm: float = 20.0                # 按标称采样间距换算的沿线段长

    def __post_init__(self) -> None:
        if self.fit_type not in FIT_TYPES:
            raise ValueError(f"fit_type 必须是 {FIT_TYPES} 之一，收到 {self.fit_type!r}")
        if self.reference_mode not in ("calibrated", "fitted"):
            raise ValueError(
                f"reference_mode 必须是 'calibrated' 或 'fitted'，收到 {self.reference_mode!r}"
            )
        if self.radius_mm <= 0:
            raise ValueError("radius_mm 必须为正")
        if self.min_neighbors < 3:
            raise ValueError("min_neighbors 至少为 3（平面拟合的最低点数）")

    # -- 序列化 --
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProcessConfig":
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"未知配置项：{sorted(unknown)}")
        payload = dict(data)
        if "incidence_bins" in payload:
            payload["incidence_bins"] = tuple(
                (float(a), float(b), str(n)) for a, b, n in payload["incidence_bins"]
            )
        if "percentiles" in payload:
            payload["percentiles"] = tuple(float(v) for v in payload["percentiles"])
        return cls(**payload)

    @classmethod
    def from_json(cls, path: str | Path) -> "ProcessConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


#: 冻结口径的对外快照，写进 summary.json，便于报告首页直接引用。
def frozen_spec() -> dict[str, Any]:
    return {
        "d_work_mm": D_WORK_MM,
        "radii_mm": list(RADII_MM),
        "bootstrap_n": BOOTSTRAP_N,
        "z_nominal": Z_NOMINAL,
        "coverage_min": COVERAGE_MIN,
        "interval_half_width_max_mm": INTERVAL_HALF_WIDTH_MAX_MM,
        "metric_percentile": METRIC_PERCENTILE,
        "incidence_bins": [list(b[:2]) + [b[2]] for b in INCIDENCE_BINS],
        "na_token": NA,
        "invalid_reasons": list(INVALID_REASONS),
        "units_internal": "mm",
        "units_table_C_position": "m",
    }
