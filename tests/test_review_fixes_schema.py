"""2026-11-20 评审 S10 / S12 修复的回归用例。

覆盖三块：
- **S10**：表 C 的单位边界（points_mm_to_m / points_m_to_mm）、表 C 拒收口径
  （严格 0/1、有限值、主键、整数、词表、正半径、σ 上限、缺测行占位）、
  原始占位符回查、表 B 刚体校验；
- **S12**：`Transform.from_matrix` 的形状口径、`Transform` 刚体约束、
  `orient_outward` 的朝向语义、`backproject` 的空深度图、`project` 的返回约定；
- 空输入语义：空表校验与写出不炸。

命名约定：本轮用例统一以 ``test_s10_*`` / ``test_s12_*`` 开头，便于筛选。
运行：``.venv\\Scripts\\python.exe -m unittest discover -s tests -p "test_*.py"``
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sfa import schema  # noqa: E402
from sfa.camera import (  # noqa: E402
    Intrinsics,
    Transform,
    backproject,
    euler_zyx,
    orient_outward,
)

# ---------------------------------------------------------------- 造数辅助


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
    """合规缺测行：valid_flag=0 + 原因，p/n 全 NA，其余数值列留空。"""
    row = _point_row(valid_flag=0, invalid_reason="hole")
    for name in ("p_x", "p_y", "p_z", "n_x", "n_y", "n_z",
                 "n_sigma_deg", "fit_rmse_mm", "depth_sigma_mm", "incidence_deg",
                 "radius_mm", "n_neighbors", "planarity", "curvature", "d_signed_mm"):
        row[name] = np.nan
    row.update(overrides)
    return row


def _points_df(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=[c[0] for c in schema.POINT_COLUMNS])


def _calib_row(**overrides) -> dict:
    """一条合法表 B 记录（四个 T 均为单位阵的平铺 JSON）。"""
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
    return pd.DataFrame(list(rows), columns=[c[0] for c in schema.CALIB_COLUMNS])


def _mentions(report: schema.ValidationReport, *needles: str) -> bool:
    return any(all(n in e for n in needles) for e in report.errors)


# ---------------------------------------------------------------- S10 单位边界


class TestS10UnitBoundary(unittest.TestCase):
    """表 C 位置只保留一个命名自解释的单位边界。"""

    def test_s10_legacy_converters_removed(self):
        """to_table_c / from_table_c 必须已删除，避免两个换算入口并存。

        为什么重要：`to_point_rows` 已经输出米；再提供一个通用"任意同名表 ÷1000"
        的入口，很容易出现静默 1000 倍偏差。
        """
        self.assertFalse(hasattr(schema, "to_table_c"), "to_table_c 应已删除")
        self.assertFalse(hasattr(schema, "from_table_c"), "from_table_c 应已删除")
        self.assertTrue(callable(schema.points_mm_to_m))
        self.assertTrue(callable(schema.points_m_to_mm))

    def test_s10_points_mm_to_m_and_back(self):
        """450 mm 平面点 → 0.45 m；再乘回 450 mm，往返误差 < 1e-12。"""
        df = _points_df(_point_row(p_x=0.0, p_y=100.0, p_z=450.0))
        meters = schema.points_mm_to_m(df)
        np.testing.assert_allclose(meters["p_z"].to_numpy(float), [0.45],
                                   atol=1e-15, rtol=0, err_msg="mm→m 不是除以 1000")
        np.testing.assert_allclose(meters["n_z"].to_numpy(float), [1.0],
                                   atol=0, rtol=0, err_msg="法向不应参与单位换算")
        back = schema.points_m_to_mm(meters)
        np.testing.assert_allclose(back[["p_x", "p_y", "p_z"]].to_numpy(float),
                                   [[0.0, 100.0, 450.0]], atol=1e-12, rtol=0)
        # 不得就地修改原表
        np.testing.assert_allclose(df["p_z"].to_numpy(float), [450.0], atol=0, rtol=0)

    def test_s10_na_survives_unit_boundary(self):
        """缺测行的 NA 经换算仍是 NaN，不得变成 0。"""
        df = _points_df(_point_row(), _missing_row(point_id=1))
        meters = schema.points_mm_to_m(df)
        self.assertTrue(np.isnan(float(meters["p_x"].iloc[1])))
        back = schema.points_m_to_mm(meters)
        self.assertTrue(np.isnan(float(back["p_x"].iloc[1])))

    def test_s10_unit_boundary_rejects_missing_columns(self):
        """缺 p_z 列时必须抛中文 ValueError，不能悄悄跳过换算。"""
        df = _points_df(_point_row()).drop(columns=["p_z"])
        with self.assertRaises(ValueError) as ctx:
            schema.points_mm_to_m(df)
        self.assertIn("p_z", str(ctx.exception))


# ---------------------------------------------------------------- S10 表 C 校验


class TestS10PointsValidation(unittest.TestCase):
    """表 C 拒收口径补齐后的正反例。"""

    def test_s10_valid_flag_nan_rejected(self):
        """valid_flag=NaN 必须报错，不能再被 fillna(0) 当作缺测行放过。"""
        rep = schema.validate_points(_points_df(_point_row(valid_flag=np.nan)))
        self.assertFalse(rep.ok, "valid_flag=NaN 未被拒收")
        self.assertTrue(_mentions(rep, "valid_flag"), rep.errors)

    def test_s10_valid_flag_outside_0_1_rejected(self):
        """valid_flag=2 / -1 必须报错。"""
        for bad in (2, -1):
            rep = schema.validate_points(_points_df(_point_row(valid_flag=bad)))
            with self.subTest(valid_flag=bad):
                self.assertFalse(rep.ok)
                self.assertTrue(_mentions(rep, "valid_flag"), rep.errors)

    def test_s10_non_finite_values_rejected(self):
        """有效行的 p/n/n_sigma/rmse/depth_sigma/incidence 出现 inf 必须报错。"""
        for name in ("p_x", "p_y", "p_z", "n_x", "n_y", "n_z",
                     "n_sigma_deg", "fit_rmse_mm", "depth_sigma_mm", "incidence_deg"):
            rep = schema.validate_points(_points_df(_point_row(**{name: np.inf})))
            with self.subTest(column=name):
                self.assertFalse(rep.ok, f"{name}=inf 未被拒收")
                self.assertTrue(_mentions(rep, name), rep.errors)

    def test_s10_primary_key_blank_rejected(self):
        """acq_id/path_id 空串或 NA、point_id 为空都必须报错。"""
        cases = [
            {"acq_id": ""},
            {"path_id": "NA"},
            {"point_id": np.nan},
        ]
        for patch in cases:
            rep = schema.validate_points(_points_df(_point_row(**patch)))
            key = next(iter(patch))
            with self.subTest(**patch):
                self.assertFalse(rep.ok, f"{key} 为空未被拒收")
                self.assertTrue(_mentions(rep, key), rep.errors)

    def test_s10_point_id_must_be_integer(self):
        """point_id=1.5 必须报错。"""
        rep = schema.validate_points(_points_df(_point_row(point_id=1.5)))
        self.assertFalse(rep.ok)
        self.assertTrue(_mentions(rep, "point_id", "整数"), rep.errors)

    def test_s10_n_neighbors_must_be_integer(self):
        """n_neighbors=12.5 必须报错；0 是合法值（另有用例）。"""
        rep = schema.validate_points(_points_df(_point_row(n_neighbors=12.5)))
        self.assertFalse(rep.ok)
        self.assertTrue(_mentions(rep, "n_neighbors", "整数"), rep.errors)

    def test_s10_fit_type_blank_or_illegal_rejected(self):
        """fit_type 空串、表外取值、缺测行留空都必须报错。"""
        cases = [
            _point_row(fit_type=""),
            _point_row(fit_type="spline"),
            _missing_row(point_id=1, fit_type=np.nan),
        ]
        for row in cases:
            rep = schema.validate_points(_points_df(row))
            with self.subTest(fit_type=row["fit_type"]):
                self.assertFalse(rep.ok)
                self.assertTrue(_mentions(rep, "fit_type"), rep.errors)

    def test_s10_view_set_illegal_rejected(self):
        """view_set 必须在 {single, dual} 内。"""
        for bad in ("unknown", ""):
            rep = schema.validate_points(_points_df(_point_row(view_set=bad)))
            with self.subTest(view_set=bad):
                self.assertFalse(rep.ok)
                self.assertTrue(_mentions(rep, "view_set"), rep.errors)

    def test_s10_radius_must_be_positive_and_finite(self):
        """radius_mm=0 / -5 / inf 必须报错。"""
        for bad in (0.0, -5.0, np.inf):
            rep = schema.validate_points(_points_df(_point_row(radius_mm=bad)))
            with self.subTest(radius_mm=bad):
                self.assertFalse(rep.ok)
                self.assertTrue(_mentions(rep, "radius_mm"), rep.errors)

    def test_s10_n_sigma_upper_bound(self):
        """n_sigma_deg=90 通过，90.1 报错（1σ 角不确定度不可能几十度）。"""
        ok = schema.validate_points(_points_df(_point_row(n_sigma_deg=90.0)))
        self.assertTrue(ok.ok, f"90° 应视为合法上限：{ok.errors}")
        bad = schema.validate_points(_points_df(_point_row(n_sigma_deg=90.1)))
        self.assertFalse(bad.ok, "n_sigma_deg=90.1 未被拒收")
        self.assertTrue(_mentions(bad, "n_sigma_deg"), bad.errors)

    def test_s10_legal_zero_values_accepted(self):
        """n_neighbors=0、curvature=0、坐标分量为 0 都是合法值。"""
        rep = schema.validate_points(_points_df(
            _point_row(point_id=0, n_neighbors=0, curvature=0.0,
                       p_x=0.0, p_y=0.0, p_z=0.0)
        ))
        self.assertTrue(rep.ok, f"合法零值被误拒：{rep.errors}")

    def test_s10_missing_row_may_carry_incidence(self):
        """缺测行的 p/n 必须 NA，但 incidence_deg 等其余数值列可为空或有值。"""
        rep = schema.validate_points(_points_df(
            _point_row(point_id=0),
            _missing_row(point_id=1, incidence_deg=45.0),
            _missing_row(point_id=2, incidence_deg=30.0, fit_type="quadric"),
        ))
        self.assertTrue(rep.ok, f"带标称入射角的缺测行被误拒：{rep.errors}")

    def test_s10_missing_row_triple_zero_placeholder_rejected(self):
        """缺测行位置三分量同时为 0 → 报占位错误。"""
        rep = schema.validate_points(_points_df(
            _missing_row(point_id=1, p_x=0.0, p_y=0.0, p_z=0.0)
        ))
        self.assertFalse(rep.ok)
        self.assertTrue(_mentions(rep, "占位"), rep.errors)

    def test_s10_missing_row_single_zero_rejected(self):
        """缺测行只填一个 0 也违反"p 必须 NA"，错误信息须提到 NA。"""
        rep = schema.validate_points(_points_df(_missing_row(point_id=1, p_x=0.0)))
        self.assertFalse(rep.ok)
        self.assertTrue(_mentions(rep, "p_x", "NA"), rep.errors)

    def test_s10_valid_table_still_passes(self):
        """合规的有效行 + 缺测行仍必须通过（防止新规则一刀切）。"""
        rep = schema.validate_points(_points_df(
            _point_row(point_id=0),
            _point_row(point_id=1, n_x=0.6, n_z=0.8),
            _missing_row(point_id=2),
            _missing_row(point_id=3, invalid_reason="too_few", incidence_deg=12.0),
        ))
        self.assertEqual(rep.errors, [], f"合法点表被误拒：{rep.errors}")


# ---------------------------------------------------------------- S10 原始占位符


class TestS10Placeholders(unittest.TestCase):
    """read_table / scan_placeholders 要能回查原始文本里的空值写法。"""

    def setUp(self):
        tmpdir = tempfile.TemporaryDirectory(prefix="sfa_ph_")
        self.addCleanup(tmpdir.cleanup)
        self.tmp = Path(tmpdir.name)

    def test_s10_scan_placeholders_counts_tokens(self):
        """空单元格、NA、NULL、- 分别计数，规范记号 NA 也如实统计。"""
        counts = schema.scan_placeholders(io.StringIO("a,b\n1,NA\n2,\n3,NULL\n4,-\n"))
        self.assertEqual(counts["b"], {"NA": 1, "": 1, "NULL": 1, "-": 1})
        self.assertNotIn("a", counts, "没有占位符的列不应出现在结果里")

    def test_s10_read_table_keep_na_literal_attrs(self):
        """keep_na_literal=True 把原始占位符统计放进 df.attrs["raw_missing"]。"""
        path = self.tmp / "p.csv"
        _points_df(_point_row(point_id=0), _missing_row(point_id=1)).to_csv(
            path, index=False, na_rep="NULL", lineterminator="\n"
        )
        back = schema.read_table(path, keep_na_literal=True)
        self.assertIn("raw_missing", back.attrs)
        counts = back.attrs["raw_missing"]
        self.assertEqual(counts["p_x"]["NULL"], 1, "缺测行的 p_x 应写入非规范占位 NULL")
        self.assertEqual(counts["invalid_reason"]["NULL"], 1, "有效行的空原因应写入 NULL")

        rep = schema.validate_points(back)
        self.assertFalse(rep.ok, "使用 NULL 占位的表未被拒收")
        self.assertTrue(_mentions(rep, "非规范空值记号"), rep.errors)
        # 默认读法保持不变：占位符仍解析为 NaN
        default = schema.read_table(path)
        self.assertNotIn("raw_missing", default.attrs)
        self.assertTrue(np.isnan(float(default["p_x"].iloc[1])))

    def test_s10_canonical_na_not_flagged(self):
        """只写规范 NA 的表经占位符检查仍应通过。"""
        path = self.tmp / "ok.csv"
        schema.write_table(_points_df(_point_row(point_id=0), _missing_row(point_id=1)),
                           path, schema.POINT_COLUMNS)
        rep = schema.validate_points(schema.read_table(path, keep_na_literal=True))
        self.assertTrue(rep.ok, f"规范 NA 表被误拒：{rep.errors}")


# ---------------------------------------------------------------- S10 表 B 刚体


class TestS10CalibrationRigidity(unittest.TestCase):
    """表 B 的 T_* 必须通过刚体校验。"""

    @staticmethod
    def _matrix_json(m: np.ndarray) -> str:
        return json.dumps(m.tolist())

    def test_s10_scaled_matrix_rejected(self):
        """带尺度（diag(2,1,1,1)）的矩阵必须拒收。"""
        rep = schema.validate_calibration(_calib_df(
            _calib_row(T_cam1_base=self._matrix_json(np.diag([2.0, 1.0, 1.0, 1.0])))
        ))
        self.assertFalse(rep.ok, "带尺度的标定矩阵未被拒收")
        self.assertTrue(_mentions(rep, "T_cam1_base", "刚体"), rep.errors)

    def test_s10_reflection_rejected(self):
        """det=−1 的镜像旋转必须拒收。"""
        rep = schema.validate_calibration(_calib_df(
            _calib_row(T_cam2_base=self._matrix_json(np.diag([1.0, 1.0, -1.0, 1.0])))
        ))
        self.assertFalse(rep.ok, "镜像（det=-1）矩阵未被拒收")
        self.assertTrue(_mentions(rep, "T_cam2_base"), rep.errors)

    def test_s10_bad_last_row_rejected(self):
        """末行不是 [0,0,0,1] 必须拒收，不能被静默丢弃重写。"""
        m = np.eye(4)
        m[3, 3] = 99.0
        rep = schema.validate_calibration(_calib_df(
            _calib_row(T_flange_tool=self._matrix_json(m))
        ))
        self.assertFalse(rep.ok, "错误末行的矩阵未被拒收")
        self.assertTrue(_mentions(rep, "T_flange_tool"), rep.errors)

    def test_s10_non_finite_matrix_rejected(self):
        """含 NaN 的矩阵必须拒收。"""
        m = np.eye(4)
        m[0, 3] = np.nan
        rep = schema.validate_calibration(_calib_df(
            _calib_row(T_cam1_cam2=self._matrix_json(m))
        ))
        self.assertFalse(rep.ok, "含 NaN 的标定矩阵未被拒收")
        self.assertTrue(_mentions(rep, "T_cam1_cam2"), rep.errors)

    def test_s10_valid_rigid_matrix_passes(self):
        """合法刚体（旋转+平移）必须通过。"""
        m = np.eye(4)
        m[:3, :3] = euler_zyx(5.0, -10.0, 20.0)
        m[:3, 3] = [10.0, -20.0, 300.0]
        rep = schema.validate_calibration(_calib_df(
            _calib_row(T_cam1_base=self._matrix_json(m))
        ))
        self.assertEqual(rep.errors, [], f"合法刚体矩阵被误拒：{rep.errors}")


# ---------------------------------------------------------------- S12 Transform


class TestS12Transform(unittest.TestCase):
    """Transform：只接受明确形状，并强制刚体约束。"""

    def test_s12_from_matrix_accepts_only_4x4_or_flat16(self):
        """(4,4) 与 (16,) 接受；2×8、(1,16)、(3,3)、15 元素一律中文 ValueError。"""
        m = np.eye(4)
        Transform.from_matrix(m)
        Transform.from_matrix(m.reshape(-1))
        for bad in (m.reshape(2, 8), m.reshape(1, 16), np.eye(3), m.reshape(-1)[:15]):
            with self.subTest(shape=np.asarray(bad).shape):
                with self.assertRaises(ValueError) as ctx:
                    Transform.from_matrix(bad)
                self.assertIn("形状", str(ctx.exception))

    def test_s12_transform_rejects_non_orthonormal_rotation(self):
        """带尺度的 R 必须在构造时抛错。"""
        with self.assertRaises(ValueError) as ctx:
            Transform(R=np.diag([2.0, 1.0, 1.0]), t=np.zeros(3))
        self.assertIn("正交", str(ctx.exception))

    def test_s12_transform_rejects_reflection(self):
        """det=−1 的镜像 R 必须抛错。"""
        with self.assertRaises(ValueError) as ctx:
            Transform(R=np.diag([1.0, 1.0, -1.0]), t=np.zeros(3))
        self.assertIn("det", str(ctx.exception))

    def test_s12_transform_rejects_non_finite_translation(self):
        """t 含 NaN/inf 必须抛错。"""
        for bad in (np.array([np.nan, 0.0, 0.0]), np.array([np.inf, 0.0, 0.0])):
            with self.subTest(t=bad):
                with self.assertRaises(ValueError) as ctx:
                    Transform(R=np.eye(3), t=bad)
                self.assertIn("非有限", str(ctx.exception))

    def test_s12_from_matrix_rejects_bad_homogeneous_row(self):
        """from_matrix 的末行校验：不是 [0,0,0,1] 直接拒收。"""
        m = np.eye(4)
        m[3] = [0.0, 0.0, 0.0, 99.0]
        with self.assertRaises(ValueError) as ctx:
            Transform.from_matrix(m)
        self.assertIn("末行", str(ctx.exception))

    def test_s12_valid_transform_roundtrip(self):
        """合法刚体变换构造、求逆、施加仍与 4×4 矩阵运算一致。"""
        T = Transform(R=euler_zyx(12.0, -7.0, 33.0), t=np.array([120.0, -45.0, 380.0]))
        pts = np.array([[1.0, 2.0, 3.0], [-40.0, 5.0, 0.0]])
        np.testing.assert_allclose(T.inverse().apply(T.apply(pts)), pts,
                                   atol=1e-9, rtol=0)
        np.testing.assert_array_equal(T.matrix[3], [0.0, 0.0, 0.0, 1.0])


# ---------------------------------------------------------------- S12 法向朝向


class TestS12OrientOutward(unittest.TestCase):
    """orient_outward 的第二参数语义是"点指向相机"。"""

    def test_s12_orient_outward_keeps_normal_facing_camera(self):
        """法向已朝相机（点积为正）时保持原方向。"""
        out = orient_outward([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
                             [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
        np.testing.assert_allclose(out, [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
                                   atol=1e-12, rtol=0,
                                   err_msg="已朝相机的法向被错误翻转")

    def test_s12_orient_outward_flips_normal_away_from_camera(self):
        """法向背离相机（点积为负）时翻到相机一侧。"""
        out = orient_outward([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]],
                             [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
        np.testing.assert_allclose(out, [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]],
                                   atol=1e-12, rtol=0,
                                   err_msg="背离相机的法向未被翻转")
        np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-12, rtol=0)


# ---------------------------------------------------------------- S12 相机接口


class TestS12CameraInterfaces(unittest.TestCase):
    """backproject 的空输入与 project 的返回约定。"""

    def test_s12_backproject_empty_depth_returns_empty(self):
        """空深度图与整帧无效都必须返回 (0,3) 点云，而不是报错。"""
        empty_intr = Intrinsics(fx=1.0, fy=1.0, cx=0.0, cy=0.0, width=0, height=0)
        pts, uu, vv = backproject(np.zeros((0, 0)), empty_intr)
        self.assertEqual(pts.shape, (0, 3))
        self.assertEqual(uu.shape, (0,))
        self.assertEqual(vv.shape, (0,))

        intr = Intrinsics(fx=550.0, fy=550.0, cx=2.0, cy=2.0, width=4, height=4)
        pts2, _, _ = backproject(np.full((4, 4), np.nan), intr)
        self.assertEqual(pts2.shape, (0, 3), "整帧无效的深度图未返回空点云")

    def test_s12_project_returns_pixels_only(self):
        """project 只返回 (u,v)，输入第三列按轴向深度参与透视除法。"""
        intr = Intrinsics(fx=100.0, fy=100.0, cx=0.0, cy=0.0, width=10, height=10)
        result = intr.project([[0.0, 0.0, 450.0], [45.0, 0.0, 450.0]])
        self.assertEqual(len(result), 2, "project 不应再返回深度")
        u, v = result
        np.testing.assert_allclose(u, [0.0, 10.0], atol=1e-12, rtol=0)
        np.testing.assert_allclose(v, [0.0, 0.0], atol=1e-12, rtol=0)


# ---------------------------------------------------------------- 空输入语义


class TestS10EmptyInputs(unittest.TestCase):
    """空表是合法输入：校验与写出都不能炸。"""

    def setUp(self):
        tmpdir = tempfile.TemporaryDirectory(prefix="sfa_empty_")
        self.addCleanup(tmpdir.cleanup)
        self.tmp = Path(tmpdir.name)

    def test_s10_empty_points_table_passes(self):
        """空表（仅列定义）校验通过且不报错。"""
        rep = schema.validate_points(schema.empty_dataframe(schema.POINT_COLUMNS))
        self.assertTrue(rep.ok, f"空表被误拒：{rep.errors}")
        self.assertEqual(rep.n_rows, 0)

    def test_s10_empty_table_write_read_roundtrip(self):
        """空表可写出、可读回、仍能通过校验。"""
        path = schema.write_table(schema.empty_dataframe(schema.POINT_COLUMNS),
                                  self.tmp / "points.csv", schema.POINT_COLUMNS)
        self.assertTrue(path.is_file())
        back = schema.read_table(path, keep_na_literal=True)
        self.assertEqual(len(back), 0)
        self.assertEqual(list(back.columns), [c[0] for c in schema.POINT_COLUMNS])
        self.assertTrue(schema.validate_points(back).ok)


if __name__ == "__main__":
    unittest.main(verbosity=2)
