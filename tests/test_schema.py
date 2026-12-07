"""``sfa.schema`` 表 A / 表 B / 表 C 的建表、读写、校验与模板测试。

三条硬规定（见 schema.py 头注释）在这里逐条落到断言上：
1. 缺测位也要有行，缺测行用 `valid_flag=0` + `invalid_reason`；
2. 空值只写 `NA`，不得用空串、0 或 -1；
3. 位置落表用米、库内用毫米，唯一单位边界是 points_mm_to_m / points_m_to_mm。

运行：``python -m unittest discover -s tests -v``
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sfa import config as C  # noqa: E402
from sfa.schema import (  # noqa: E402
    ACQ_COLUMNS,
    CALIB_COLUMNS,
    POINT_COLUMNS,
    ValidationReport,
    empty_dataframe,
    make_templates,
    points_m_to_mm,
    points_mm_to_m,
    read_table,
    validate_acquisition,
    validate_calibration,
    validate_points,
    write_table,
)


# ---------------------------------------------------------------- 造数辅助


def _names(columns) -> list[str]:
    return [c[0] for c in columns]


def _acq_row(**overrides) -> dict:
    """一条合法的表 A 记录（全部必填列都有值）。"""
    row = {
        "acq_id": "A0001",
        "datetime": "2026-11-20T10:00:00",
        "object_id": "OBJ-01",
        "phantom_id": "PH-01",
        "material": "MAT-A",
        "pose_id": 1,
        "view_id": "V1",
        "view_set": "single",
        "cam_serial": "SN-DEMO",
        "cam_fw": "1.2.3",
        "depth_mode": "NFOV",
        "exposure_us": 300.0,
        "laser_power": 1.0,
        "nominal_range_mm": 450.0,
        "incidence_deg": 12.5,
        "ambient_note": "室内日光灯",
        "temp_C": 22.5,
        "calib_version": "CAL-001",
        "sync_mode": "single",
        "raw_path": "raw/A0001",
        "operator": "OP-01",
    }
    row.update(overrides)
    return row


def _acq_df(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=_names(ACQ_COLUMNS))


def _calib_row(**overrides) -> dict:
    """一条合法的表 B 记录：4 个 T 用展平的 16 元素 JSON。"""
    ident = json.dumps(np.eye(4).reshape(-1).tolist())
    row = {
        "calib_version": "CAL-001",
        "method": "stereo_zhang",
        "fx": 550.0,
        "fy": 550.0,
        "cx": 319.5,
        "cy": 239.5,
        "dist_coeffs": "0,0,0,0,0",
        "T_cam1_base": ident,
        "T_cam2_base": ident,
        "T_cam1_cam2": ident,
        "T_flange_tool": ident,
        "n_poses_used": 24,
        "reproj_rms_px": 0.35,
        "holdout_pos_err_mm": 0.8,
        "holdout_rot_err_deg": 0.05,
        "std_trans_mm": 0.3,
        "std_rot_deg": 0.02,
    }
    row.update(overrides)
    return row


def _calib_df(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=_names(CALIB_COLUMNS))


def _point_row(**overrides) -> dict:
    """一条合法（valid_flag=1）的表 C 记录。"""
    row = {
        "acq_id": "A0001",
        "path_id": "P1",
        "point_id": 0,
        "p_x": 10.0,
        "p_y": 20.0,
        "p_z": 400.0,
        "n_x": 0.0,
        "n_y": 0.0,
        "n_z": 1.0,
        "n_sigma_deg": 1.5,
        "fit_rmse_mm": 0.2,
        "depth_sigma_mm": 1.2,
        "incidence_deg": 10.0,
        "fit_type": "plane",
        "radius_mm": 10.0,
        "n_neighbors": 30,
        "planarity": 0.95,
        "curvature": 0.001,
        "valid_flag": 1,
        "invalid_reason": np.nan,
        "view_set": "single",
        "d_signed_mm": 0.1,
    }
    row.update(overrides)
    return row


def _missing_row(**overrides) -> dict:
    """一条合规的缺测行：valid_flag=0 + 原因 + 位置/法向全 NA。"""
    row = _point_row(valid_flag=0, invalid_reason="hole")
    for name in ("p_x", "p_y", "p_z", "n_x", "n_y", "n_z",
                 "n_sigma_deg", "fit_rmse_mm", "depth_sigma_mm", "incidence_deg",
                 "radius_mm", "n_neighbors", "planarity", "curvature", "d_signed_mm"):
        row[name] = np.nan
    row.update(overrides)
    return row


def _points_df(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=_names(POINT_COLUMNS))


def _errors_mention(report: ValidationReport, needle: str) -> bool:
    return any(needle in e for e in report.errors)


# ---------------------------------------------------------------- 建表


class TestEmptyDataframe(unittest.TestCase):
    """空表骨架必须与列定义严格一致。"""

    def test_column_names_and_order(self):
        """三张表的列名与列序必须与列定义逐项相同。

        为什么重要：CSV 靠列序与列名落盘；多一列少一列都会让下游按名取列
        拿到 NA，且 validate 只在表 A 上才会拒收缺列。
        """
        for columns in (ACQ_COLUMNS, CALIB_COLUMNS, POINT_COLUMNS):
            df = empty_dataframe(columns)
            with self.subTest(n_cols=len(columns)):
                self.assertEqual(list(df.columns), _names(columns))
                self.assertEqual(len(df), 0, "模板表必须是空表")

    def test_dtypes_follow_column_kind(self):
        """float 列为 float64、int 列为 int64、其余为 object。

        为什么重要：空表 dtype 决定模板的初值类型；整型列若初始化为 object，
        首次填写后再读回会变成字符串，主键比较失效。
        """
        df = empty_dataframe(POINT_COLUMNS)
        kinds = {name: kind for name, kind, _ in POINT_COLUMNS}
        self.assertEqual(df["p_x"].dtype, np.dtype("float64"))
        self.assertEqual(df["point_id"].dtype, np.dtype("int64"))
        self.assertEqual(df["acq_id"].dtype, np.dtype("object"))
        self.assertEqual(kinds["p_x"], "float")
        self.assertEqual(kinds["point_id"], "int")


# ---------------------------------------------------------------- 读写往返


class TestWriteReadRoundTrip(unittest.TestCase):
    """write_table → read_table 的落盘契约。"""

    def setUp(self):
        tmpdir = tempfile.TemporaryDirectory(prefix="sfa_schema_")
        self.addCleanup(tmpdir.cleanup)
        self.tmp = Path(tmpdir.name)

    def test_numeric_values_na_and_column_order_preserved(self):
        """数值列保持数值、NA 读回为 NaN、列序不变。

        为什么重要：表 A/B/C 是各条工作线共用的交付口径；
        若 NA 变成字符串 "NA"，后续 `<= 0` 之类比较会静默失效。
        """
        df = _acq_df(
            _acq_row(acq_id="A0001", pose_id=1, temp_C=22.5, exposure_us=300.0),
            _acq_row(acq_id="A0002", pose_id=2, temp_C=23.75, exposure_us=np.nan),
        )
        path = self.tmp / "acq.csv"
        write_table(df, path, ACQ_COLUMNS)
        back = read_table(path)

        self.assertEqual(list(back.columns), _names(ACQ_COLUMNS), "列序被改变")
        self.assertEqual(len(back), 2)
        self.assertEqual(back["acq_id"].tolist(), ["A0001", "A0002"])
        self.assertEqual(back["pose_id"].tolist(), [1, 2])
        self.assertTrue(pd.api.types.is_numeric_dtype(back["pose_id"]),
                        "整型列读回后不再是数值类型")
        np.testing.assert_allclose(back["temp_C"].to_numpy(float), [22.5, 23.75],
                                   atol=0, rtol=0)
        self.assertEqual(float(back["exposure_us"].iloc[0]), 300.0)
        self.assertTrue(np.isnan(back["exposure_us"].iloc[1]),
                        "NA 未读回为 NaN")

        # 落盘文本里缺测必须写成 NA，而不是空串或 0
        text = path.read_text(encoding="utf-8")
        self.assertIn(f",{C.NA}", text, f"缺测值未写成 {C.NA} 记号")

    def test_empty_string_in_required_column_is_rejected(self):
        """必填列写空串必须被 validate_acquisition 拒收（内存表与落盘两条路径）。

        为什么重要：规范 §2 规定空值只能写 NA；空串在 CSV 里会被 pandas
        读成 NaN，看似"没问题"，但内存表里它是合法字符串，必须当场拦住。
        """
        for bad in ("", "   ", "NA", "na", "N/A", "-"):
            df = _acq_df(_acq_row(operator=bad))
            rep = validate_acquisition(df)
            with self.subTest(bad=repr(bad)):
                self.assertFalse(rep.ok, f"operator={bad!r} 未被拒收")
                self.assertTrue(_errors_mention(rep, "operator"),
                                f"错误信息未指出 operator：{rep.errors}")

        # 落盘再读回也不能漏网（空串读回为 NaN，应仍然报错）
        path = self.tmp / "blank.csv"
        df = _acq_df(_acq_row(operator=""))
        write_table(df, path, ACQ_COLUMNS)
        rep_round = validate_acquisition(read_table(path))
        self.assertFalse(rep_round.ok, "空串经 CSV 往返后被当成合法值")

    def test_missing_column_is_rejected(self):
        """缺列必须报错（表 A）。

        为什么重要：缺一列意味着这次采集的某个元信息根本没记录，
        无法事后补，只能在落表时拒收。
        """
        df = _acq_df(_acq_row()).drop(columns=["calib_version"])
        rep = validate_acquisition(df)
        self.assertFalse(rep.ok)
        self.assertTrue(_errors_mention(rep, "缺列"))
        self.assertTrue(_errors_mention(rep, "calib_version"))


# ---------------------------------------------------------------- 表 A 词表


class TestAcquisitionVocabulary(unittest.TestCase):
    """表 A 的枚举列必须按词表校验。"""

    def test_illegal_values_rejected(self):
        """view_id=V3 / material=MAT-C / sync_mode=foo 都必须报错。

        为什么重要：词表是跨工作线的对照键；出现表外取值时分组统计会
        多出空组，覆盖率与重复性报表出现无法解释的空白。
        """
        cases = {
            "view_id": "V3",
            "material": "MAT-C",
            "sync_mode": "foo",
        }
        for column, bad in cases.items():
            df = _acq_df(_acq_row(**{column: bad}))
            rep = validate_acquisition(df)
            with self.subTest(column=column, bad=bad):
                self.assertFalse(rep.ok, f"{column}={bad} 未被拒收")
                self.assertTrue(_errors_mention(rep, column),
                                f"错误信息未指出 {column}：{rep.errors}")

    def test_legal_values_pass(self):
        """词表内取值必须通过（含多行不同取值）。

        为什么重要：正例保证校验不是"一律拒收"的假阳性；
        跨视角（V1/V2）与双视角同步（sequential）是正式实验的常态。
        """
        df = _acq_df(
            _acq_row(acq_id="A0001", view_id="V1", material="MAT-A",
                     view_set="single", sync_mode="single"),
            _acq_row(acq_id="A0002", view_id="V2", material="MAT-B",
                     view_set="dual", sync_mode="simultaneous"),
            _acq_row(acq_id="A0003", view_id="V2", material="MAT-B",
                     view_set="dual", sync_mode="sequential"),
        )
        rep = validate_acquisition(df)
        self.assertEqual(rep.errors, [], f"合法表被误拒：{rep.errors}")
        self.assertTrue(rep.ok)

    def test_duplicate_acq_id_rejected(self):
        """acq_id 重复必须报错。

        为什么重要：acq_id 是 raw 目录名与表 C 外键；重复会让两次采集的
        点云混在同一个路径下，事后无法拆分。
        """
        df = _acq_df(_acq_row(acq_id="A0001"), _acq_row(acq_id="A0001"))
        rep = validate_acquisition(df)
        self.assertFalse(rep.ok)
        self.assertTrue(_errors_mention(rep, "acq_id"))


# ---------------------------------------------------------------- 表 B


class TestCalibrationTable(unittest.TestCase):
    """表 B：位姿矩阵与留出残差是标定交付的硬接口。"""

    def test_non_4x4_matrix_rejected(self):
        """T_cam1_base 只有 9 个元素（3×3）时必须报错。

        为什么重要：3×3 常常是"只交了旋转忘了平移"的典型错误；
        若被接受，相机位姿会缺平移，整张点云落到原点附近。
        """
        bad = json.dumps(np.eye(3).reshape(-1).tolist())
        rep = validate_calibration(_calib_df(_calib_row(T_cam1_base=bad)))
        self.assertFalse(rep.ok)
        self.assertTrue(_errors_mention(rep, "T_cam1_base"), rep.errors)
        self.assertTrue(_errors_mention(rep, "4×4"), rep.errors)

    def test_invalid_json_rejected(self):
        """T_cam1_base 不是合法 JSON 时必须报错。

        为什么重要：手填标定表时最容易漏括号；解析失败若被吞掉，
        这一行会被当成"没填"，而没填恰恰是最难发现的。
        """
        rep = validate_calibration(_calib_df(_calib_row(T_cam1_base="[[1,2],[3,4]")))
        self.assertFalse(rep.ok)
        self.assertTrue(_errors_mention(rep, "JSON"), rep.errors)

    def test_empty_holdout_error_rejected(self):
        """holdout_pos_err_mm 为空必须报错。

        为什么重要：《一阶段规划》§9 硬接口 1：只交 T 不算完成，
        必须带留出残差；没有留出误差就无法证明标定可用。
        """
        rep = validate_calibration(_calib_df(_calib_row(holdout_pos_err_mm=np.nan)))
        self.assertFalse(rep.ok)
        self.assertTrue(_errors_mention(rep, "holdout_pos_err_mm"), rep.errors)
        self.assertTrue(_errors_mention(rep, "硬接口"), rep.errors)

    def test_valid_row_passes_with_both_matrix_forms(self):
        """展平 16 元素与嵌套 4×4 两种 JSON 写法都应通过。

        为什么重要：草案允许矩阵在 CSV 里展开；两种写法都有人用，
        校验必须同时接受，否则协作者之间会互相"判不合格"。
        """
        nested = json.dumps(np.eye(4).tolist())
        rep = validate_calibration(_calib_df(_calib_row(T_cam2_base=nested)))
        self.assertEqual(rep.errors, [], f"合法标定行被误拒：{rep.errors}")
        self.assertTrue(rep.ok)

    def test_16_elements_but_not_4x4_rejected(self):
        """16 个元素但不是 4×4（如 2×8）的 T 必须报错。

        为什么重要：规范的拒收口径是"不是 4×4"，而不是"元素数不是 16"。
        当前实现（schema.py:290）只比较 arr.size，2×8 会静默通过，
        直到下游 from_matrix 才报错、或被错误 reshape 成位姿。
        该退化情形已在源码中修复，本用例转为正式断言。
        """
        bad = json.dumps([[0.0] * 8, [0.0] * 8])
        rep = validate_calibration(_calib_df(_calib_row(T_cam1_base=bad)))
        self.assertFalse(rep.ok, "2×8 的 T_cam1_base 未被拒收")


# ---------------------------------------------------------------- 表 C


class TestPointsTable(unittest.TestCase):
    """表 C 的拒收规则：逐条构造反例 + 正例。"""

    def test_missing_column_rejected(self):
        """缺 n_z 列必须报错。

        为什么重要：法向三列缺一列时，"单位化"检查会退化成二维长度，
        所有法向看起来都"合格"，错误被完全掩盖。
        """
        df = _points_df(_point_row()).drop(columns=["n_z"])
        rep = validate_points(df)
        self.assertFalse(rep.ok)
        self.assertTrue(_errors_mention(rep, "缺列"))
        self.assertTrue(_errors_mention(rep, "n_z"))

    def test_valid_row_with_empty_n_sigma_rejected(self):
        """valid_flag=1 但 n_sigma_deg 为空必须报错。

        为什么重要：n_sigma 是法向角误差的 1σ，逐点不确定度直接由它传播；
        有效点缺这个值，误差预算就少一项，报告会低估不确定度。
        """
        rep = validate_points(_points_df(_point_row(n_sigma_deg=np.nan)))
        self.assertFalse(rep.ok)
        self.assertTrue(_errors_mention(rep, "n_sigma_deg"), rep.errors)

    def test_non_unit_normal_rejected(self):
        """法向长度为 2.0 必须报错（容差 1e-3）。

        为什么重要：法向未单位化时入射角 arccos 会取到 2 这种非法值，
        np.clip 之后全部变成 0°，法向角误差统计恒为 0。
        """
        rep = validate_points(_points_df(_point_row(n_x=0.0, n_y=0.0, n_z=2.0)))
        self.assertFalse(rep.ok)
        self.assertTrue(_errors_mention(rep, "法向未单位化"), rep.errors)

    def test_invalid_row_without_reason_rejected(self):
        """valid_flag=0 但 invalid_reason 为空必须报错。

        为什么重要：缺测原因决定这条线能否用于覆盖率分析；
        没有原因的缺测行等于"不知道为什么没测"，无法复盘。
        """
        rep = validate_points(_points_df(_missing_row(invalid_reason=np.nan)))
        self.assertFalse(rep.ok)
        self.assertTrue(_errors_mention(rep, "invalid_reason"), rep.errors)

    def test_invalid_row_with_position_rejected(self):
        """valid_flag=0 但 p_x 填 0 必须报错。

        为什么重要：规范禁止用 0/-1 代替 NA；填 0 的点会以原点参与
        偏差统计，把 P95 拉到一个虚假的大值。
        """
        rep = validate_points(_points_df(_missing_row(p_x=0.0)))
        self.assertFalse(rep.ok)
        self.assertTrue(_errors_mention(rep, "p_x"), rep.errors)
        self.assertTrue(_errors_mention(rep, "NA"), rep.errors)

    def test_duplicate_primary_key_rejected(self):
        """(acq_id, path_id, point_id) 重复必须报错。

        为什么重要：主键是"一次采集的一个采样位"的唯一标识；
        重复会让同一个采样位被计两次，覆盖率分母虚增。
        """
        df = _points_df(_point_row(point_id=3), _point_row(point_id=3))
        rep = validate_points(df)
        self.assertFalse(rep.ok)
        self.assertTrue(_errors_mention(rep, "主键"), rep.errors)

    def test_planarity_out_of_range_rejected(self):
        """planarity 超出 [0,1] 必须报错（1.5 与 -0.1 各测一次）。

        为什么重要：planarity 是"邻域是否适合平面拟合"的判据；
        超出物理范围说明拟合公式或分母写错，不能只当警告。
        """
        for bad in (1.5, -0.1):
            rep = validate_points(_points_df(_point_row(planarity=bad)))
            with self.subTest(planarity=bad):
                self.assertFalse(rep.ok, f"planarity={bad} 未被拒收")
                self.assertTrue(_errors_mention(rep, "planarity"), rep.errors)

    def test_all_valid_table_passes(self):
        """全部为有效点、字段合规的表必须通过。

        为什么重要：正例保证拒收规则不是"永远报错"；否则校验形同虚设。
        """
        df = _points_df(
            _point_row(point_id=0),
            _point_row(point_id=1, n_x=0.6, n_y=0.0, n_z=0.8),
        )
        rep = validate_points(df)
        self.assertEqual(rep.errors, [], f"合法点表被误拒：{rep.errors}")
        self.assertTrue(rep.ok)

    def test_table_with_missing_rows_passes(self):
        """含缺测行（valid_flag=0 + 原因 + 位置/法向 NA）的表必须通过。

        为什么重要：规范要求缺测位也保留一行；若这种表被判不合格，
        大家就会倾向于"缺测就不落行"，覆盖率分母随之失真。
        """
        df = _points_df(
            _point_row(point_id=0),
            _missing_row(point_id=1),
            _missing_row(point_id=2, invalid_reason="too_few"),
        )
        rep = validate_points(df)
        self.assertEqual(rep.errors, [], f"含合规缺测行的表被误拒：{rep.errors}")
        self.assertTrue(rep.ok)
        self.assertEqual(rep.n_rows, 3)


# ---------------------------------------------------------------- 单位换算


class TestTableCUnits(unittest.TestCase):
    """表 C 位置单位：库内 mm，落表 m；唯一边界是 points_mm_to_m / points_m_to_mm。"""

    def test_mm_to_m_and_back(self):
        """points_mm_to_m 把位置除以 1000，points_m_to_mm 乘回，往返误差 < 1e-12。

        为什么重要：草案规定表 C 位置单位是米；若某处漏换或换两次，
        误差是 1000 倍量级，但数值仍"看起来合理"（400 mm → 0.4 m 或 400000 mm）。
        """
        df = _points_df(_point_row(p_x=12.345, p_y=-67.89, p_z=401.2))
        meters = points_mm_to_m(df)

        np.testing.assert_allclose(meters["p_x"].to_numpy(float), [0.012345],
                                   atol=1e-15, rtol=0, err_msg="mm→m 未除以 1000")
        np.testing.assert_array_equal(meters["n_z"].to_numpy(float),
                                      df["n_z"].to_numpy(float),
                                      err_msg="法向不应做单位换算")
        # 不得就地修改原表
        np.testing.assert_array_equal(df["p_x"].to_numpy(float), [12.345])

        back = points_m_to_mm(meters)
        np.testing.assert_allclose(
            back[["p_x", "p_y", "p_z"]].to_numpy(float),
            df[["p_x", "p_y", "p_z"]].to_numpy(float),
            atol=1e-12, rtol=0, err_msg="m→mm 往返误差超过 1e-12 mm",
        )

    def test_na_stays_na_through_unit_conversion(self):
        """缺测行的 NA 经单位换算仍是 NaN，不得变成 0。

        为什么重要：0/1000 = 0 是最容易发生的静默污染；缺测位一旦变成
        原点，偏差统计立刻失真。
        """
        df = _points_df(_point_row(), _missing_row(point_id=1))
        meters = points_mm_to_m(df)
        self.assertTrue(np.isnan(float(meters["p_x"].iloc[1])),
                        "缺测位的 p_x 经换算后不是 NaN")
        back = points_m_to_mm(meters)
        self.assertTrue(np.isnan(float(back["p_x"].iloc[1])),
                        "缺测位往返后不是 NaN")


# ---------------------------------------------------------------- 模板


class TestMakeTemplates(unittest.TestCase):
    """data/ 目录骨架。"""

    def setUp(self):
        tmpdir = tempfile.TemporaryDirectory(prefix="sfa_tpl_")
        self.addCleanup(tmpdir.cleanup)
        self.root = Path(tmpdir.name)

    def test_templates_and_directories(self):
        """三张 CSV 存在且表头等于列定义；raw/truth/phantom/docs 与 README.md 存在。

        为什么重要：模板是第一次采集前落地的目录契约；表头错一列，
        全组人填出来的 CSV 都对不上，事后合并要人工返工。
        """
        paths = make_templates(self.root)

        self.assertEqual(set(paths), {"acquisition", "calibration", "points"})
        expected = {
            "acquisition": (Path("meta") / "acquisition.csv", ACQ_COLUMNS),
            "calibration": (Path("calib") / "calibration.csv", CALIB_COLUMNS),
            "points": (Path("points") / "points_template.csv", POINT_COLUMNS),
        }
        for key, (rel, columns) in expected.items():
            path = paths[key]
            with self.subTest(table=key):
                self.assertEqual(path, self.root / rel)
                self.assertTrue(path.is_file(), f"{path} 未生成")
                header = path.read_text(encoding="utf-8").splitlines()[0]
                self.assertEqual(header, ",".join(_names(columns)),
                                 f"{key} 表头与列定义不一致")

        for sub in ("raw", "truth", "phantom", "docs"):
            with self.subTest(dir=sub):
                self.assertTrue((self.root / sub).is_dir(), f"{sub}/ 目录缺失")
        readme = self.root / "README.md"
        self.assertTrue(readme.is_file(), "README.md 未生成")
        self.assertGreater(len(readme.read_text(encoding="utf-8")), 0)

    def test_templates_are_idempotent(self):
        """重复调用 make_templates 不得报错，也不得清空已有 README。

        为什么重要：模板会在每次开工前重跑；若它会覆盖 README，
        组内补充的目录说明会一次次丢失。
        """
        make_templates(self.root)
        readme = self.root / "README.md"
        readme.write_text("# 手工补充说明\n", encoding="utf-8")
        make_templates(self.root)
        self.assertEqual(readme.read_text(encoding="utf-8"), "# 手工补充说明\n",
                         "重复生成模板覆盖了已有 README")


# ---------------------------------------------------------------- 报告格式


class TestValidationReportFormat(unittest.TestCase):
    """ValidationReport 的文本输出。"""

    def test_ok_report_contains_pass(self):
        """无错误时 format() 必须包含"通过"。

        为什么重要：这条文本会直接贴进报告与日志；若通过的表也显示"拒收"，
        现场会误判整批数据不可用。
        """
        rep = ValidationReport("表 C 点级记录", n_rows=3)
        self.assertTrue(rep.ok)
        text = rep.format()
        self.assertIn("通过", text)
        self.assertNotIn("拒收", text)
        self.assertIn("表 C 点级记录", text)
        self.assertIn("3", text)

    def test_error_report_contains_reject_and_message(self):
        """有错误时 format() 必须包含"拒收"与具体错误文本。

        为什么重要：拒收却不说明原因，等于让人去猜哪一列错了。
        """
        rep = ValidationReport("表 A 采集记录", n_rows=1)
        rep.add_error("必填列 operator 有 1 行为空")
        self.assertFalse(rep.ok)
        text = rep.format()
        self.assertIn("拒收", text)
        self.assertIn("operator", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
