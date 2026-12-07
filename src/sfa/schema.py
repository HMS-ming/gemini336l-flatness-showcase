"""数据字典落地与校验（表 A / 表 B / 表 C）。

对应《数据定义与误差传递实施草案》§2。三条硬规定在这里体现：

1. **缺测位也要有行**。表 C 对每个预定采样位一行，缺测行用
   `valid_flag=0` + `invalid_reason` 记录，位置与法向留 `NA`。
2. **空值只写 `NA`**，不得用空串、`0` 或 `-1`；缺测行的 p/n 一旦填了 0，
   覆盖率分母虽然正确，偏差统计会被拉向原点。`read_table(keep_na_literal=True)`
   / `scan_placeholders` 可以回查原始文本里到底写的是什么。
3. **位置落表用米**（表 C `p_x/p_y/p_z` 单位为 m），库内部一律毫米。
   **唯一的单位边界**是 `points_mm_to_m` / `points_m_to_mm`；
   `SampleResult.to_point_rows` 的输出已经是米，调用前必须知道输入单位，
   不得再叠加第二次换算（否则静默产生 1000 倍偏差）。

与草案表的唯一偏差（已在 README 记录）：`K`、`T_*` 这类矩阵在 CSV 里
展开为列或 JSON 字符串，因为 CSV 存不了二维数组。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from . import config as C
from .camera import Transform

# ---------------------------------------------------------------- 列定义

Col = tuple[str, str, bool]  # (列名, 类型, 是否必填)
#: 类型取值：str / int / float / vec4x4(JSON 字符串)

ACQ_COLUMNS: tuple[Col, ...] = (
    ("acq_id", "str", True),
    ("datetime", "str", True),
    ("object_id", "str", True),
    ("phantom_id", "str", True),
    ("material", "str", True),
    ("pose_id", "int", True),
    ("view_id", "str", True),
    ("view_set", "str", True),
    ("cam_serial", "str", True),
    ("cam_fw", "str", True),
    ("depth_mode", "str", True),
    ("exposure_us", "float", False),
    ("laser_power", "float", False),
    ("nominal_range_mm", "float", True),
    ("incidence_deg", "float", True),
    ("ambient_note", "str", True),
    ("temp_C", "float", True),
    ("calib_version", "str", True),
    ("sync_mode", "str", True),
    ("raw_path", "str", True),
    ("operator", "str", True),
)

CALIB_COLUMNS: tuple[Col, ...] = (
    ("calib_version", "str", True),
    ("method", "str", True),
    ("fx", "float", True),
    ("fy", "float", True),
    ("cx", "float", True),
    ("cy", "float", True),
    ("dist_coeffs", "str", True),
    ("T_cam1_base", "str", True),
    ("T_cam2_base", "str", True),
    ("T_cam1_cam2", "str", True),
    ("T_flange_tool", "str", True),
    ("n_poses_used", "int", True),
    ("reproj_rms_px", "float", True),
    ("holdout_pos_err_mm", "float", True),
    ("holdout_rot_err_deg", "float", True),
    ("std_trans_mm", "float", True),
    ("std_rot_deg", "float", True),
)

POINT_COLUMNS: tuple[Col, ...] = (
    ("acq_id", "str", True),
    ("path_id", "str", True),
    ("point_id", "int", True),
    ("p_x", "float", True),
    ("p_y", "float", True),
    ("p_z", "float", True),
    ("n_x", "float", True),
    ("n_y", "float", True),
    ("n_z", "float", True),
    ("n_sigma_deg", "float", True),
    ("fit_rmse_mm", "float", True),
    ("depth_sigma_mm", "float", True),
    ("incidence_deg", "float", True),
    ("fit_type", "str", True),
    ("radius_mm", "float", True),
    ("n_neighbors", "int", True),
    ("planarity", "float", True),
    ("curvature", "float", False),
    ("valid_flag", "int", True),
    ("invalid_reason", "str", True),
    ("view_set", "str", True),
    ("d_signed_mm", "float", False),
)

#: 表 C 中"有效行必须非空且有限"的数值列。
POINT_NUMERIC_REQUIRED: tuple[str, ...] = (
    "p_x", "p_y", "p_z",
    "n_x", "n_y", "n_z",
    "n_sigma_deg", "fit_rmse_mm", "depth_sigma_mm", "incidence_deg",
    "radius_mm", "n_neighbors", "planarity",
)

#: 表 C 位置三分量（单位边界只作用于这三列）。
POSITION_COLUMNS: tuple[str, ...] = ("p_x", "p_y", "p_z")

#: 有效行 `n_sigma_deg` 的合理上限，度。1σ 角不确定度不可能是几十度量级；
#: 超过通常意味着法向退化（共线/共面）或 bootstrap 未剔除退化重拟合。
N_SIGMA_MAX_DEG: float = 90.0

#: 原始 CSV 里可能出现的空值记号。规范只允许 `C.NA`（"NA"）。
PLACEHOLDER_TOKENS: tuple[str, ...] = ("", "NA", "NULL", "null", "-")

ACQ_VOCAB: dict[str, Iterable[str]] = {
    "view_id": ("V1", "V2"),
    "view_set": ("single", "dual"),
    "sync_mode": ("single", "simultaneous", "sequential"),
    "material": ("MAT-A", "MAT-B"),
}

_MISSING_TOKENS = {"", "na", "n/a", "nan", "none", "null", "-"}


# ---------------------------------------------------------------- 建表 / 读写


def empty_dataframe(columns: Sequence[Col]) -> pd.DataFrame:
    """按列定义建空表，类型对齐，供采集模板与测试使用。"""
    data: dict[str, pd.Series] = {}
    for name, kind, _req in columns:
        if kind == "float":
            data[name] = pd.Series(dtype="float64")
        elif kind == "int":
            data[name] = pd.Series(dtype="int64")
        else:
            data[name] = pd.Series(dtype="object")
    return pd.DataFrame(data)


def _coerce(df: pd.DataFrame, columns: Sequence[Col]) -> pd.DataFrame:
    out = df.copy()
    for name, kind, _req in columns:
        if name not in out.columns:
            out[name] = pd.NA
        if kind == "float":
            out[name] = pd.to_numeric(out[name], errors="coerce").astype("float64")
        elif kind == "int":
            out[name] = pd.to_numeric(out[name], errors="coerce")
            # 缺测行的整型字段允许为空，保持 float 后再按需转
        else:
            out[name] = out[name].astype("object").where(out[name].notna(), pd.NA)
    return out


def write_table(df: pd.DataFrame, path: str | Path, columns: Sequence[Col]) -> Path:
    """写 CSV：统一 UTF-8、缺测写 `NA`、列序固定。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    out = _coerce(df, columns)[[c[0] for c in columns]]
    out.to_csv(p, index=False, encoding="utf-8", na_rep=C.NA, lineterminator="\n")
    return p


def scan_placeholders(path: str | Path) -> dict[str, dict[str, int]]:
    """按原始文本再读一遍 CSV，统计每列里各空值记号的出现次数。

    以 ``keep_default_na=False`` 读入，才能区分字面 ``NA`` 与空单元格、
    ``NULL``、``-`` 等写法（默认解析会把它们统统变成 NaN，事后无法回查）。
    返回 ``{列名: {记号: 次数}}``，只收录出现过的记号；记号集合见
    :data:`PLACEHOLDER_TOKENS`。规范只接受 ``NA``，其余都算非规范占位。

    参数可为路径或可 rewind 的文件对象。
    """
    if hasattr(path, "seek"):
        path.seek(0)
    raw = pd.read_csv(path, encoding="utf-8", keep_default_na=False, dtype=str)
    counts: dict[str, dict[str, int]] = {}
    for col in raw.columns:
        per_col: dict[str, int] = {}
        for tok in PLACEHOLDER_TOKENS:
            n = int((raw[col] == tok).sum())
            if n:
                per_col[tok] = n
        if per_col:
            counts[str(col)] = per_col
    return counts


def read_table(path: str | Path, keep_na_literal: bool = False) -> pd.DataFrame:
    """读 CSV：`NA` 视为空值。

    默认行为不变（`NA`/空串/`NULL`/`-` 都解析成 NaN）。``keep_na_literal=True``
    时额外把原始占位符统计写入 ``df.attrs["raw_missing"]``（结构同
    :func:`scan_placeholders`），供 :func:`validate_points` 报
    "使用了非规范空值记号"。
    """
    df = pd.read_csv(path, encoding="utf-8", keep_default_na=True)
    if keep_na_literal:
        df.attrs["raw_missing"] = scan_placeholders(path)
    return df


# ---------------------------------------------------------------- 表 C 换算
#
# 唯一的米 ↔ 毫米单位边界。库内部一律毫米；表 C 的位置列（p_x/p_y/p_z）
# 落盘用米。`SampleResult.to_point_rows` 输出的已经是米，不要再套一次。


def _convert_positions(df: pd.DataFrame, func: str, factor: float) -> pd.DataFrame:
    missing = [c for c in POSITION_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{func}：表 C 位置列缺失 {missing}，无法换算单位")
    out = df.copy()
    for name in POSITION_COLUMNS:
        try:
            vals = out[name].astype("float64")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{func}：列 {name} 含非数值内容，不能换算单位（{exc}）") from exc
        out[name] = vals * factor
    return out


def points_mm_to_m(df: pd.DataFrame) -> pd.DataFrame:
    """表 C 位置：库内毫米 → 落表米（p_* 除以 1000），返回副本。

    **这是唯一的毫米→米单位边界，调用前必须确认输入确实是毫米。**
    `SampleResult.to_point_rows()` 的输出已经是米，再套本函数会静默造成
    1000 倍偏差。只换算 p_x/p_y/p_z；法向与其余列保持原值，NA 保持 NA。
    """
    return _convert_positions(df, "points_mm_to_m", 1.0 / 1000.0)


def points_m_to_mm(df: pd.DataFrame) -> pd.DataFrame:
    """表 C 位置：落表米 → 库内毫米（p_* 乘以 1000），返回副本。

    **这是唯一的米→毫米单位边界，调用前必须确认输入确实是米。**
    读回的 CSV 位置列是米；只有在内部毫米口径下继续计算时才调用本函数。
    对已经是毫米的表再用一次会静默放大 1000 倍。只换算 p_x/p_y/p_z；
    法向与其余列保持原值，NA 保持 NA。
    """
    return _convert_positions(df, "points_m_to_mm", 1000.0)


# ---------------------------------------------------------------- 校验


@dataclass
class ValidationReport:
    """校验结果。`errors` 非空即拒收。"""

    table: str
    n_rows: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def add_error(self, msg: str) -> None:
        self.errors.append(msg)

    def add_warning(self, msg: str) -> None:
        self.warnings.append(msg)

    def to_dict(self) -> dict[str, Any]:
        return {
            "table": self.table,
            "n_rows": self.n_rows,
            "ok": self.ok,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }

    def format(self) -> str:
        head = f"[{self.table}] 行数 {self.n_rows} · {'通过' if self.ok else '拒收'}"
        lines = [head]
        lines += [f"  ✗ {e}" for e in self.errors[:20]]
        if len(self.errors) > 20:
            lines.append(f"  … 另有 {len(self.errors) - 20} 条错误")
        lines += [f"  ! {w}" for w in self.warnings[:10]]
        if len(self.warnings) > 10:
            lines.append(f"  … 另有 {len(self.warnings) - 10} 条警告")
        return "\n".join(lines)


def _check_columns(df: pd.DataFrame, columns: Sequence[Col], rep: ValidationReport) -> None:
    missing = [c[0] for c in columns if c[0] not in df.columns]
    if missing:
        rep.add_error(f"缺列：{missing}")
    extra = [c for c in df.columns if c not in {x[0] for x in columns}]
    if extra:
        rep.add_warning(f"存在规范外列（不拒收，但不得混入表 C 主口径）：{extra}")


def _check_required(df: pd.DataFrame, columns: Sequence[Col], rep: ValidationReport) -> None:
    for name, _kind, required in columns:
        if not required or name not in df.columns:
            continue
        blank = df[name].isna()
        if isinstance(df[name].dtype, object):
            blank = blank | df[name].astype(str).str.strip().str.lower().isin(_MISSING_TOKENS)
        n_blank = int(blank.sum())
        if n_blank:
            rep.add_error(f"必填列 {name} 有 {n_blank} 行为空")


def _blank_mask(series: pd.Series) -> pd.Series:
    """空值/空白/占位记号（NA、空串、NULL、-）掩码，字符串列同时看文本。"""
    blank = series.isna()
    if series.dtype == object or pd.api.types.is_string_dtype(series):
        blank = blank | series.astype(str).str.strip().str.lower().isin(_MISSING_TOKENS)
    return blank


def _check_vocab(df: pd.DataFrame, rep: ValidationReport) -> None:
    for name, allowed in ACQ_VOCAB.items():
        if name not in df.columns:
            continue
        vals = set(df[name].dropna().astype(str).unique())
        bad = vals - set(allowed)
        if bad:
            rep.add_error(f"{name} 出现非法取值 {sorted(bad)}，允许 {list(allowed)}")


def validate_acquisition(df: pd.DataFrame) -> ValidationReport:
    rep = ValidationReport("表 A 采集记录", n_rows=len(df))
    _check_columns(df, ACQ_COLUMNS, rep)
    if not rep.ok:
        return rep
    _check_required(df, ACQ_COLUMNS, rep)
    _check_vocab(df, rep)
    if "acq_id" in df.columns and df["acq_id"].duplicated().any():
        dup = df.loc[df["acq_id"].duplicated(), "acq_id"].tolist()
        rep.add_error(f"acq_id 重复：{dup[:5]}")
    for name in ("nominal_range_mm", "incidence_deg", "temp_C"):
        if name in df.columns:
            if (df[name].dropna() <= 0).any() and name != "incidence_deg":
                rep.add_error(f"{name} 出现非正值")
            if name == "incidence_deg" and ((df[name].dropna() < 0) | (df[name].dropna() > 180)).any():
                rep.add_error("incidence_deg 超出 [0, 180]")
    return rep


def validate_calibration(df: pd.DataFrame) -> ValidationReport:
    rep = ValidationReport("表 B 标定记录", n_rows=len(df))
    _check_columns(df, CALIB_COLUMNS, rep)
    if not rep.ok:
        return rep
    _check_required(df, CALIB_COLUMNS, rep)
    for name in ("T_cam1_base", "T_cam2_base", "T_cam1_cam2", "T_flange_tool"):
        for i, raw in enumerate(df[name].tolist()):
            if pd.isna(raw):
                continue  # 空值已由 _check_required 报出
            try:
                arr = np.asarray(json.loads(str(raw)), dtype=float)
            except Exception:
                rep.add_error(f"{name} 第 {i} 行不是合法 JSON 矩阵")
                continue
            # 只数元素个数不够：2×8 也有 16 个元素，但下游 from_matrix 会炸
            if arr.size != 16 or arr.shape not in {(16,), (4, 4)}:
                rep.add_error(f"{name} 第 {i} 行不是 4×4（得到形状 {arr.shape}）")
                continue
            # 刚体校验与 Transform 复用同一解析器：有限、R 正交、det=+1、
            # 末行 [0,0,0,1]。带尺度或镜像的外参会污染位置、射线与法向。
            try:
                Transform.from_matrix(arr)
            except ValueError as exc:
                rep.add_error(f"{name} 第 {i} 行不是合法刚体变换：{exc}")
    # 标定交付的硬接口：只交 T 不算完成，必须带留出残差与标准差
    # （《一阶段规划_工作版》§9 硬接口 1）
    for name in ("holdout_pos_err_mm", "holdout_rot_err_deg", "std_trans_mm", "std_rot_deg"):
        if name in df.columns and df[name].isna().any():
            rep.add_error(f"{name} 存在空值：留出残差与标准差是标定交付的硬接口")
    return rep


def validate_points(df: pd.DataFrame) -> ValidationReport:
    """表 C 校验。这是各条工作线共用的拒收口径。

    有效行（``valid_flag=1``）：
      - 主键 ``acq_id`` / ``path_id`` / ``point_id`` 非空，``point_id`` 为整数；
      - ``POINT_NUMERIC_REQUIRED`` 各列非空且**有限**（inf 拒收），法向单位化；
      - ``radius_mm`` 为正的有限值；``n_sigma_deg`` ∈ [0, 90]；
      - ``n_neighbors`` 为整数（``0`` 是合法值）。

    缺测行（``valid_flag=0``）：
      - ``invalid_reason`` 非空且在词表内；``p_*`` / ``n_*`` 必须 NA；
      - 其余数值列（含 ``incidence_deg``）可为空也可有值——缺测位允许用
        标称法向补入射角，供分层覆盖率的分母使用。

    全表：
      - ``valid_flag`` 严格为 0/1，**NA 直接拒收**（不再当作无效行放过）；
      - ``fit_type`` 非空且在 ``{"plane", "quadric"}``，``view_set`` ∈ {"single", "dual"}；
      - 合法零值不受影响：``n_neighbors=0``、``curvature=0``、有效行坐标为 0 都允许。

    "不得以 0/-1 代替 NA"的判据限度：缺测行的 p/n 一律必须 NA，因此任何填了
    数值的分量都会被拒；另外对"三个位置分量同时恰为 0"的缺测行单独报占位
    提示。单个分量为 0 **不**当作占位——坐标系里 0 是合法坐标，所以不能写
    "p_x==0 就拒收"这种一刀切判据；有效行即使 p_x=p_y=p_z=0 也合法。
    """
    rep = ValidationReport("表 C 点级记录", n_rows=len(df))
    _check_columns(df, POINT_COLUMNS, rep)
    if not rep.ok:
        return rep

    # 0) 原始占位符（仅当调用方用 read_table(keep_na_literal=True) 读过表）
    raw_missing = getattr(df, "attrs", {}).get("raw_missing") or {}
    for col, tokens in raw_missing.items():
        bad = {tok: n for tok, n in tokens.items() if tok != C.NA}
        if bad:
            shown = ", ".join(f"{tok!r}×{n}" for tok, n in sorted(bad.items()))
            rep.add_error(f"{col} 使用了非规范空值记号（{shown}）；规范要求空值只写 {C.NA}")

    # 空表（空模板）是合法输入：列齐、零行即通过，不做任何逐行运算
    if len(df) == 0:
        return rep

    # 1) 主键：非空 + point_id 整数 + 唯一
    for name in ("acq_id", "path_id"):
        blank = _blank_mask(df[name])
        if blank.any():
            rep.add_error(f"主键 {name} 有 {int(blank.sum())} 行为空")
    raw_pid = df["point_id"]
    pid = pd.to_numeric(raw_pid, errors="coerce")
    pid_blank = _blank_mask(raw_pid)
    if pid_blank.any():
        rep.add_error(f"主键 point_id 有 {int(pid_blank.sum())} 行为空")
    unparsed = raw_pid.notna() & ~pid_blank & pid.isna()
    if unparsed.any():
        rep.add_error(f"point_id 必须是整数，{int(unparsed.sum())} 行无法解析为数值")
    fractional = pid.notna() & (pid % 1 != 0)
    if fractional.any():
        rep.add_error(f"point_id 必须是整数，{int(fractional.sum())} 行出现小数")
    keys = ["acq_id", "path_id", "point_id"]
    if df.duplicated(keys).any():
        rep.add_error("主键 (acq_id, path_id, point_id) 重复")

    # 2) valid_flag 严格 0/1：NA 直接报错，不能靠 fillna 混过去
    raw_flag = df["valid_flag"]
    flag = pd.to_numeric(raw_flag, errors="coerce")
    flag_bad = raw_flag.isna() | (raw_flag.notna() & flag.isna())
    if flag_bad.any():
        rep.add_error(
            f"valid_flag 有 {int(flag_bad.sum())} 行为空或非数值；必须严格写 0 或 1（不得用 NA）"
        )
    known = flag.dropna()
    if not known.isin([0, 1]).all():
        rep.add_error(f"valid_flag 出现非 0/1 取值：{sorted(set(known.unique()) - {0, 1})[:5]}")
    valid = ((flag == 1) & flag.notna()).astype(bool)
    n_valid = int(valid.sum())
    n_invalid = int((~valid).sum())

    # 3) 有效行：必填数值非空、有限、范围
    for name in POINT_NUMERIC_REQUIRED:
        raw = df.loc[valid, name]
        num = pd.to_numeric(raw, errors="coerce")
        blank = _blank_mask(raw) | (raw.notna() & num.isna())
        if blank.any():
            rep.add_error(f"valid_flag=1 的行在 {name} 上有 {int(blank.sum())} 个空值或非数值")
        finite = num.dropna().to_numpy(dtype=float)
        n_nonfinite = int((~np.isfinite(finite)).sum())
        if n_nonfinite:
            rep.add_error(f"valid_flag=1 的行在 {name} 上有 {n_nonfinite} 个非有限值（inf）")

    for name, lo, hi in (
        ("n_sigma_deg", 0.0, N_SIGMA_MAX_DEG),
        ("fit_rmse_mm", 0.0, None),
        ("depth_sigma_mm", 0.0, None),
        ("incidence_deg", 0.0, 180.0),
        ("planarity", 0.0, 1.0),
        ("n_neighbors", 0, None),
    ):
        vals = pd.to_numeric(df.loc[valid, name], errors="coerce").to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        if lo is not None and (vals < lo).any():
            rep.add_error(f"{name} 出现小于 {lo} 的值（有效行）")
        if hi is not None and (vals > hi).any():
            if name == "n_sigma_deg":
                rep.add_error(
                    f"n_sigma_deg 出现大于 {hi:g}° 的值（有效行）；"
                    "1σ 角不确定度不可能是几十度量级，通常是法向退化或 bootstrap 未剔除退化重拟合"
                )
            else:
                rep.add_error(f"{name} 出现大于 {hi} 的值（有效行）")

    radii = pd.to_numeric(df.loc[valid, "radius_mm"], errors="coerce").to_numpy(dtype=float)
    radii = radii[np.isfinite(radii)]
    if radii.size and (radii <= 0).any():
        rep.add_error("radius_mm 必须是正的有限值（有效行）")

    neighbors = pd.to_numeric(df.loc[valid, "n_neighbors"], errors="coerce").dropna()
    if (neighbors % 1 != 0).any():
        rep.add_error(
            f"n_neighbors 必须是整数，{int((neighbors % 1 != 0).sum())} 行出现小数"
        )

    if n_valid:
        n = df.loc[valid, ["n_x", "n_y", "n_z"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        norm = np.linalg.norm(n, axis=1)
        bad = ~(np.abs(norm - 1.0) <= 1e-3)  # NaN 也判不合格（上面已单独报过）
        if bad.any():
            dev = np.abs(norm[bad] - 1.0)
            dev = dev[np.isfinite(dev)]
            detail = f"最大偏差 {float(dev.max()):.3g}" if dev.size else "含非有限分量"
            rep.add_error(f"法向未单位化：{int(bad.sum())} 行，{detail}")

    # 4) 缺测行：必须给原因；p/n 必须 NA；其余数值列（含 incidence_deg）允许有值
    if n_invalid:
        reason_raw = df.loc[~valid, "invalid_reason"]
        blank_reason = _blank_mask(reason_raw)
        if blank_reason.any():
            rep.add_error(f"valid_flag=0 的行有 {int(blank_reason.sum())} 行未填 invalid_reason")
        reasons = set(reason_raw[~blank_reason].astype(str).str.strip().unique())
        bad_reasons = reasons - set(C.INVALID_REASONS)
        if bad_reasons:
            rep.add_error(f"invalid_reason 出现规范外取值 {sorted(bad_reasons)}")

        # 三个位置分量同时恰为 0 → 典型的 (0,0,0) 占位；单独给提示，
        # 避免与下面逐列的"必须 NA"重复计数。
        pcols = df.loc[~valid, list(POSITION_COLUMNS)].apply(pd.to_numeric, errors="coerce")
        placeholder_p = pcols.notna().all(axis=1) & (pcols.to_numpy(dtype=float) == 0).all(axis=1)
        if placeholder_p.any():
            rep.add_error(
                f"valid_flag=0 的行有 {int(placeholder_p.sum())} 行的位置三分量同时为 0，"
                "疑似以 (0,0,0) 占位代替 NA；坐标系里的单个 0 是合法值，"
                "故只在三分量全零时判占位"
            )

        for name in ("p_x", "p_y", "p_z", "n_x", "n_y", "n_z"):
            filled = df.loc[~valid, name].notna()
            if name in POSITION_COLUMNS:
                filled = filled & ~placeholder_p
            if filled.any():
                rep.add_error(
                    f"valid_flag=0 的行在 {name} 上有 {int(filled.sum())} 行填了数值；"
                    "缺测位必须留 NA（不得以 0 或 -1 代替）"
                )

    # 5) 全表：fit_type 必须非空且在词表内
    raw_fit = df["fit_type"]
    fit_blank = _blank_mask(raw_fit)
    if fit_blank.any():
        rep.add_error(f"fit_type 有 {int(fit_blank.sum())} 行为空；表 C 每行都必须写拟合类型")
    fit_vals = set(raw_fit[~fit_blank].astype(str).str.strip().unique())
    bad_fit = fit_vals - set(C.FIT_TYPES)
    if bad_fit:
        rep.add_error(f"fit_type 出现非法取值 {sorted(bad_fit)}，允许 {list(C.FIT_TYPES)}")

    # 6) 全表：view_set 必须在 {single, dual}
    raw_view = df["view_set"]
    view_blank = _blank_mask(raw_view)
    if view_blank.any():
        rep.add_error(f"view_set 有 {int(view_blank.sum())} 行为空")
    view_vals = set(raw_view[~view_blank].astype(str).str.strip().unique())
    bad_view = view_vals - {"single", "dual"}
    if bad_view:
        rep.add_error(f"view_set 出现非法取值 {sorted(bad_view)}，允许 ['single', 'dual']")

    # 7) 邻域半径口径（提示，不拒收）
    if radii.size:
        seen = sorted(set(np.round(radii, 3)))
        off = [r for r in seen if not any(abs(r - rd) < 1e-6 for rd in C.RADII_MM)]
        if off:
            rep.add_warning(f"radius_mm 出现三档之外的取值 {off}（邻域口径为 5/10/20 mm）")

    # 8) 本次采集的有效点比例（口径提示，不拒收）
    ratio = n_valid / len(df)
    if ratio < 0.85:
        rep.add_warning(f"有效点比例 {ratio:.3f} 低于指标 3 的目标 0.85")
    return rep


# ---------------------------------------------------------------- 模板


def make_templates(root: str | Path) -> dict[str, Path]:
    """生成 data/ 目录骨架与空表，供第一次采集前落地。"""
    root = Path(root)
    rel = {
        "acquisition": Path("meta") / "acquisition.csv",
        "calibration": Path("calib") / "calibration.csv",
        "points": Path("points") / "points_template.csv",
    }
    paths: dict[str, Path] = {}
    for kind, (name, cols) in {
        "acquisition": ("表 A 采集记录", ACQ_COLUMNS),
        "calibration": ("表 B 标定记录", CALIB_COLUMNS),
        "points": ("表 C 点级记录", POINT_COLUMNS),
    }.items():
        path = root / rel[kind]
        paths[kind] = write_table(empty_dataframe(cols), path, cols)
        _ = name
    (root / "raw").mkdir(parents=True, exist_ok=True)
    (root / "truth").mkdir(parents=True, exist_ok=True)
    (root / "phantom").mkdir(parents=True, exist_ok=True)
    (root / "docs").mkdir(parents=True, exist_ok=True)
    readme = root / "README.md"
    if not readme.exists():
        readme.write_text(
            "# data/ 目录\n\n"
            "按《数据定义与误差传递实施草案》§2 与《一阶段规划_工作版》§6.1 建立。\n\n"
            "```\n"
            "raw/<acq_id>/            原始深度、彩色、内参、时间戳（只读）\n"
            "calib/<calib_version>/   标定文件 + 记录表\n"
            "meta/acquisition.csv     表 A 采集记录（一次采集一行）\n"
            "calib/calibration.csv    表 B 标定记录（一个版本一行）\n"
            "points/<acq_id>.csv      表 C 点级记录（每个采样位一行，含缺测）\n"
            "truth/                   独立测量真值（表 E）\n"
            "phantom/                 CAD 标称几何、打印复测、涂层工艺\n"
            "docs/                    报告、图、视频\n"
            "```\n\n"
            "`raw/` 与 `calib/` 设只读；移动相机、底座或工具后必须升 `calib_version`。\n",
            encoding="utf-8",
        )
    return paths


def dataframe_to_json_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """把表按 NA 约定序列化为可嵌入报告 JSON 的记录（NaN → "NA"）。"""
    records: list[dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        clean: dict[str, Any] = {}
        for k, v in row.items():
            if v is None or (isinstance(v, float) and np.isnan(v)):
                clean[k] = C.NA
            elif isinstance(v, (np.integer,)):
                clean[k] = int(v)
            elif isinstance(v, (np.floating,)):
                clean[k] = float(v)
            else:
                clean[k] = v
        records.append(clean)
    return records
