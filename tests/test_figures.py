"""出图模块自测：验证每个 plot 函数能落盘、不抛异常，覆盖空数据与全缺测退化路径。

只检查结构（文件存在且非空），不做像素级比对。
"""

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sfa import figures  # noqa: E402
from sfa.results import SampleResult  # noqa: E402
from sfa.surface import GridMap, PointAttributes, ReferenceSurface  # noqa: E402


# ---------------------------------------------------------------- 测试数据


def _make_grid(all_nan: bool = False) -> GridMap:
    """20×16 网格，左上角与最右两列缺测。"""
    u_edges = np.linspace(0.0, 100.0, 21)
    v_edges = np.linspace(0.0, 80.0, 17)
    u = 0.5 * (u_edges[:-1] + u_edges[1:])
    v = 0.5 * (v_edges[:-1] + v_edges[1:])
    U, V = np.meshgrid(u, v, indexing="ij")
    value = 0.4 * np.sin(U / 13.0) + 0.3 * np.cos(V / 17.0)
    value[0:3, :] = np.nan
    value[:, -2:] = np.nan
    if all_nan:
        value[:] = np.nan
    valid = np.isfinite(value)
    count = np.where(valid, 9, 0).astype(int)
    return GridMap(u_edges=u_edges, v_edges=v_edges, value=value, count=count, valid=valid)


def _make_attrs(m: int = 80, seed: int = 7) -> PointAttributes:
    rng = np.random.default_rng(seed)
    sigma = rng.gamma(2.0, 0.7, m)
    pca = sigma * rng.normal(1.0, 0.2, m)
    valid = np.ones(m, dtype=int)
    valid[::6] = 0
    reason = np.where(valid == 1, "", "too_few").astype(object)
    return PointAttributes(
        point_id=np.arange(m),
        p=rng.normal(0.0, 20.0, (m, 3)),
        n=np.tile([0.0, 0.0, 1.0], (m, 1)),
        n_sigma_deg=sigma,
        n_sigma_pca_deg=pca,
        fit_rmse_mm=rng.gamma(1.5, 0.1, m),
        depth_sigma_mm=rng.gamma(1.5, 0.2, m),
        incidence_deg=rng.uniform(0.0, 70.0, m),
        radius_mm=np.full(m, 10.0),
        n_neighbors=rng.integers(5, 40, m),
        planarity=rng.uniform(0.5, 1.0, m),
        curvature=rng.normal(0.0, 0.5, m),
        d_signed_mm=rng.normal(0.0, 0.5, m),
        valid_flag=valid,
        invalid_reason=reason,
    )


def _make_result(seed: int = 11, all_invalid: bool = False) -> SampleResult:
    rng = np.random.default_rng(seed)
    ref = ReferenceSurface.calibrated([0.0, 0.0, 1.0], [0.0, 0.0, 0.0])
    m = 90
    u = np.linspace(2.0, 98.0, m)
    v = np.linspace(2.0, 78.0, m)
    truth_p = np.column_stack([u, v, np.zeros(m)])
    truth_n = np.tile([0.0, 0.0, 1.0], (m, 1))
    attrs = _make_attrs(m=m, seed=seed)
    attrs.p = truth_p + rng.normal(0.0, 0.4, (m, 3))
    nn = truth_n + rng.normal(0.0, 0.05, (m, 3))
    attrs.n = nn / np.linalg.norm(nn, axis=1, keepdims=True)
    if all_invalid:
        attrs.valid_flag = np.zeros(m, dtype=int)
        attrs.invalid_reason = np.full(m, "fit_rmse_exceed", dtype=object)
    return SampleResult(
        acq_id="A01", object_id="plate", pose_id=1, view_set="single",
        attrs=attrs, query_u=u, query_v=v, truth_p=truth_p, truth_n=truth_n,
        ref=ref, grid=_make_grid(),
    )


def _layered(bins=None) -> dict:
    if bins is None:
        bins = [
            {"name": "<30", "range": "0-30", "n": 120, "coverage": 0.97,
             "e_n_abs_p95_mm": 2.6, "e_n_median_mm": 0.3,
             "angle_p95_deg": 4.8, "n_sigma_deg_median": 1.7},
            {"name": "30-60", "range": "30-60", "n": 85, "coverage": 0.88,
             "e_n_abs_p95_mm": 3.9, "e_n_median_mm": 0.5,
             "angle_p95_deg": 7.2, "n_sigma_deg_median": 2.6},
            # n=0 且多数字段缺失，验证容忍性
            {"name": ">60", "range": "60-90", "n": 0,
             "coverage": float("nan"), "e_n_abs_p95_mm": float("nan")},
        ]
    return {"bins": bins}


REPEAT = {
    "groups": [
        {"object_id": "plate", "pose_id": 1, "view_set": "single", "n_acq": 3,
         "n_points": 300, "sigma_mm_median": 0.08, "sigma_mm_rms": 0.11,
         "sigma_mm_p95": 0.20},
        {"object_id": "plate", "pose_id": 2, "view_set": "dual", "n_acq": 3,
         "n_points": 280, "sigma_mm_median": 0.07, "sigma_mm_rms": 0.10,
         "sigma_mm_p95": 0.18},
        {"object_id": "curved", "pose_id": 1, "view_set": "single", "n_acq": 2,
         "n_points": 250, "sigma_mm_median": 0.12, "sigma_mm_rms": 0.16,
         "sigma_mm_p95": 0.31},
    ]
}


def _detection(limit=2.0) -> dict:
    return {
        "per_class": [
            {"label": "0.5 mm", "h_mm": 0.5, "detection_rate": 0.20,
             "peak_median_mm": 0.4, "pos_err_median_mm": 2.1, "detected": False},
            {"label": "1 mm", "h_mm": 1.0, "detection_rate": 0.60,
             "peak_median_mm": 0.9, "pos_err_median_mm": 1.5, "detected": False},
            {"label": "2 mm", "h_mm": 2.0, "detection_rate": 1.00,
             "peak_median_mm": 1.9, "pos_err_median_mm": 1.0, "detected": True},
            {"label": "5 mm", "h_mm": 5.0, "detection_rate": 1.00,
             "peak_median_mm": 4.8, "pos_err_median_mm": 0.8, "detected": True},
            {"label": "10 mm", "h_mm": 10.0, "detection_rate": 1.00,
             "peak_median_mm": 9.7, "pos_err_median_mm": 0.7, "detected": True},
        ],
        "detection_limit_mm": limit,
    }


RADIUS_ROWS = [
    {"radius_mm": 5.0, "coverage": 0.93, "e_n_abs_p95_mm": 3.1, "angle_p95_deg": 6.2},
    {"radius_mm": 10.0, "coverage": 0.96, "e_n_abs_p95_mm": 2.4, "angle_p95_deg": 4.9},
    {"radius_mm": 20.0, "coverage": 0.97, "e_n_abs_p95_mm": 2.8, "angle_p95_deg": 3.8},
]


# ---------------------------------------------------------------- 测试类


class FigureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        figures.setup_matplotlib()
        cls.tmp = Path(tempfile.mkdtemp(prefix="sfa_figures_"))
        # 测试跑完必须清掉临时图，否则会在代码根留下几十个 sfa_figures_* 目录
        cls.addClassCleanup(shutil.rmtree, cls.tmp, True)

    def assert_png(self, p) -> Path:
        p = Path(p)
        self.assertTrue(p.exists(), f"文件未生成：{p}")
        size = p.stat().st_size
        self.assertGreater(size, 5 * 1024, f"{p.name} 仅 {size} 字节，疑似空图")
        return p

    # -- 基础设施 --

    def test_synthetic_note(self) -> None:
        self.assertEqual(figures.SYNTHETIC_NOTE, "合成数据（自测用），非实验结果")

    def test_setup_idempotent(self) -> None:
        figures.setup_matplotlib()
        figures.setup_matplotlib()
        import matplotlib
        self.assertEqual(matplotlib.get_backend().lower(), "agg")

    def test_save_figure_creates_parent(self) -> None:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        out = figures.save_figure(fig, self.tmp / "nested" / "dir" / "line.png")
        self.assert_png(out)
        self.assertEqual(out.suffix, ".png")

    # -- 各类图 --

    def test_deviation_map(self) -> None:
        out = figures.plot_deviation_map(_make_grid(), self.tmp / "deviation.png")
        self.assert_png(out)

    def test_deviation_map_fixed_vlim(self) -> None:
        out = figures.plot_deviation_map(_make_grid(), self.tmp / "deviation_vlim.png",
                                         vlim=(-2.0, 2.0))
        self.assert_png(out)

    def test_missing_map(self) -> None:
        out = figures.plot_missing_map(_make_grid(), self.tmp / "missing.png")
        self.assert_png(out)

    def test_layered_benefit(self) -> None:
        out = figures.plot_layered_benefit(_layered(), self.tmp / "layered.png")
        self.assert_png(out)

    def test_layered_benefit_single_bin(self) -> None:
        out = figures.plot_layered_benefit(
            _layered([{"name": "<30", "n": 10, "coverage": 0.9,
                       "e_n_abs_p95_mm": 2.0, "angle_p95_deg": 5.0}]),
            self.tmp / "layered_single.png")
        self.assert_png(out)

    def test_repeatability(self) -> None:
        out = figures.plot_repeatability(REPEAT, self.tmp / "repeat.png")
        self.assert_png(out)

    def test_normal_uncertainty(self) -> None:
        out = figures.plot_normal_uncertainty(
            [_make_attrs(seed=1), _make_attrs(seed=2)], self.tmp / "sigma.png")
        self.assert_png(out)

    def test_normal_uncertainty_downsample(self) -> None:
        out = figures.plot_normal_uncertainty(
            [_make_attrs(m=4000, seed=3)], self.tmp / "sigma_down.png")
        self.assert_png(out)

    def test_error_hist(self) -> None:
        out = figures.plot_error_hist(
            [_make_result(seed=11), _make_result(seed=12)], self.tmp / "errors.png")
        self.assert_png(out)

    def test_detection(self) -> None:
        out = figures.plot_detection(_detection(), self.tmp / "detection.png")
        self.assert_png(out)

    def test_detection_without_limit(self) -> None:
        out = figures.plot_detection(_detection(limit=None), self.tmp / "detection_nolimit.png")
        self.assert_png(out)

    def test_radius_sensitivity(self) -> None:
        out = figures.plot_radius_sensitivity(RADIUS_ROWS, self.tmp / "radius.png")
        self.assert_png(out)

    # -- 退化路径 --

    def test_all_nan_grid(self) -> None:
        bad = _make_grid(all_nan=True)
        self.assert_png(figures.plot_deviation_map(bad, self.tmp / "dev_nan.png"))
        self.assert_png(figures.plot_missing_map(bad, self.tmp / "missing_nan.png"))

    def test_empty_inputs(self) -> None:
        out = [
            figures.plot_layered_benefit({"bins": []}, self.tmp / "empty_layered.png"),
            figures.plot_repeatability({"groups": []}, self.tmp / "empty_repeat.png"),
            figures.plot_normal_uncertainty([], self.tmp / "empty_sigma.png"),
            figures.plot_error_hist([], self.tmp / "empty_errors.png"),
            figures.plot_detection({"per_class": []}, self.tmp / "empty_detection.png"),
            figures.plot_radius_sensitivity([], self.tmp / "empty_radius.png"),
        ]
        for p in out:
            self.assert_png(p)

    def test_all_invalid_result(self) -> None:
        out = figures.plot_error_hist(
            [_make_result(seed=13, all_invalid=True)], self.tmp / "errors_invalid.png")
        self.assert_png(out)

    def test_partial_dict_fields(self) -> None:
        out = figures.plot_layered_benefit(
            {"bins": [{"name": "<30", "n": 5}]}, self.tmp / "layered_partial.png")
        self.assert_png(out)


if __name__ == "__main__":
    unittest.main()
