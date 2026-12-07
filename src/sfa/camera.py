"""刚体变换与针孔相机模型：内参、反投影、投影。

坐标约定（全库统一）：
- 相机系：x 向右、y 向下、z 沿光轴向前（OpenCV / Orbbec 常规右手系）；
- 深度图上的深度是**沿光轴的 z**，不是射线距离；
- `Transform` 表示"把源系坐标变到目标系"：``p_dst = R @ p_src + t``。
  相机位姿写 `T_cam_bench`（相机 → 台架/测量系）。

参考：《数据定义与误差传递实施草案》§3 Step 2（反投影）与 §2 表 B（内参）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


# ---------------------------------------------------------------- 刚体变换

#: 刚体校验容差：‖RᵀR−I‖∞ 与 |det R−1| 的上限。双精度下合法旋转约 1e-15。
RIGID_TOL = 1e-6


@dataclass(frozen=True)
class Transform:
    """齐次变换的紧凑表示：p_dst = R @ p_src + t（只接受刚体变换）。"""

    R: np.ndarray
    t: np.ndarray

    def __post_init__(self) -> None:
        R = np.asarray(self.R, dtype=float)
        t = np.asarray(self.t, dtype=float)
        if R.shape != (3, 3):
            raise ValueError(f"R 必须是 3×3，收到 {R.shape}")
        if t.size != 3:
            raise ValueError(f"t 必须是 3 个分量，收到形状 {t.shape}")
        t = t.reshape(3)
        if not np.all(np.isfinite(R)) or not np.all(np.isfinite(t)):
            raise ValueError("R 或 t 含非有限值（NaN/inf），不能构造刚体变换")
        orth_err = float(np.abs(R.T @ R - np.eye(3)).max())
        if orth_err > RIGID_TOL:
            # 运行时消息只使用 GBK 可编码字符：Windows 控制台默认 GBK，
            # 校验失败时 run_demo/validate_data 会把它直接打印出来。
            raise ValueError(
                f"R 不是正交矩阵（max|R^T·R-I|={orth_err:.3g} > {RIGID_TOL:g}）；"
                "标定外参必须是纯旋转，带尺度或近似正交的矩阵会污染位置、射线和法向"
            )
        det = float(np.linalg.det(R))
        if abs(det - 1.0) > RIGID_TOL:
            raise ValueError(
                f"det R={det:.6g} 不等于 +1（镜像、退化或带尺度）；刚体变换要求 det R=+1"
            )
        object.__setattr__(self, "R", R)
        object.__setattr__(self, "t", t)

    # -- 基本运算 --
    def apply(self, pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, dtype=float))
        return p @ self.R.T + self.t

    def apply_dirs(self, dirs: np.ndarray) -> np.ndarray:
        d = np.atleast_2d(np.asarray(dirs, dtype=float))
        return d @ self.R.T

    def inverse(self) -> "Transform":
        Rt = self.R.T
        return Transform(R=Rt, t=-Rt @ self.t)

    def compose(self, other: "Transform") -> "Transform":
        """先 other 再 self：self ∘ other。"""
        return Transform(R=self.R @ other.R, t=self.R @ other.t + self.t)

    # -- 矩阵互转 --
    @property
    def matrix(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.R
        T[:3, 3] = self.t
        return T

    @classmethod
    def identity(cls) -> "Transform":
        return cls(R=np.eye(3), t=np.zeros(3))

    @classmethod
    def from_matrix(cls, T: Sequence[Sequence[float]]) -> "Transform":
        """只接受两种形状：``(4, 4)`` 或平铺的 ``(16,)``（CSV 里只能存后者）。

        其他任何形状都直接抛中文 ValueError——不再对"含 16 个元素"的任意
        形状（如 2×8）做静默 reshape。末行必须是齐次行 ``[0,0,0,1]``，
        刚度（R 正交、det=+1）由构造器统一校验。
        """
        M = np.asarray(T, dtype=float)
        if M.shape == (16,):
            M = M.reshape(4, 4)
        elif M.shape != (4, 4):
            raise ValueError(f"需要 4×4 矩阵或平铺的 16 元素，收到形状 {M.shape}")
        if not np.all(np.isfinite(M)):
            raise ValueError("变换矩阵含非有限值（NaN/inf）")
        last = M[3, :]
        if float(np.abs(last - np.array([0.0, 0.0, 0.0, 1.0])).max()) > RIGID_TOL:
            raise ValueError(
                f"4×4 齐次矩阵末行必须为 [0,0,0,1]，收到 {last.tolist()}；"
                "末行不合法说明矩阵不是齐次变换（不得静默丢弃重写）"
            )
        return cls(R=M[:3, :3].copy(), t=M[:3, 3].copy())

    @classmethod
    def from_rt(cls, R: Sequence[Sequence[float]], t: Sequence[float]) -> "Transform":
        return cls(R=np.asarray(R, dtype=float), t=np.asarray(t, dtype=float))

    def matrix_list(self) -> list[float]:
        return [float(v) for v in self.matrix.reshape(-1)]


def rot_x(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def rot_y(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def rot_z(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def euler_zyx(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """按 R = Rz(yaw) @ Ry(pitch) @ Rx(roll) 组合，角度单位度。"""
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def look_at(eye: Sequence[float], target: Sequence[float], up: Sequence[float] = (0, 0, 1)) -> Transform:
    """构造相机位姿：相机 z 轴指向 target，y 轴朝向 up 的投影。

    返回 T_cam_bench（``p_bench = R @ p_cam + t``）。
    """
    eye = np.asarray(eye, dtype=float)
    tgt = np.asarray(target, dtype=float)
    up = np.asarray(up, dtype=float)
    z_axis = tgt - eye
    nz = np.linalg.norm(z_axis)
    if nz < 1e-9:
        raise ValueError("eye 与 target 重合")
    z_axis = z_axis / nz
    x_axis = np.cross(np.asarray(up, dtype=float), z_axis)
    nx = np.linalg.norm(x_axis)
    if nx < 1e-9:  # up 与视线平行，换一个方向
        helper = np.array([1.0, 0.0, 0.0]) if abs(z_axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        x_axis = np.cross(helper, z_axis)
        nx = np.linalg.norm(x_axis)
    x_axis = x_axis / nx
    y_axis = np.cross(z_axis, x_axis)
    R = np.column_stack([x_axis, y_axis, z_axis])  # cam → bench
    return Transform(R=R, t=eye)


# ---------------------------------------------------------------- 内参


@dataclass(frozen=True)
class Intrinsics:
    """针孔内参。深度图默认已校平（rectified），不再套畸变。"""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx],
                         [0.0, self.fy, self.cy],
                         [0.0, 0.0, 1.0]], dtype=float)

    @property
    def K_inv(self) -> np.ndarray:
        return np.linalg.inv(self.K)

    def pixel_grid(self) -> tuple[np.ndarray, np.ndarray]:
        """返回 (u, v) 两个二维数组，形状 (H, W)。"""
        v, u = np.mgrid[0:self.height, 0:self.width]
        return u.astype(float), v.astype(float)

    def ray_dirs(self) -> np.ndarray:
        """每个像素的相机系视线方向（未归一化，z 分量为 1），形状 (H, W, 3)。"""
        u, v = self.pixel_grid()
        d = np.stack([(u - self.cx) / self.fx,
                      (v - self.cy) / self.fy,
                      np.ones_like(u)], axis=-1)
        return d

    def fov_deg(self) -> tuple[float, float]:
        hfov = 2 * np.degrees(np.arctan((self.width / 2) / self.fx))
        vfov = 2 * np.degrees(np.arctan((self.height / 2) / self.fy))
        return float(hfov), float(vfov)

    def project(self, pts_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """相机系点 → 像素坐标 ``(u, v)``，**只返回两列**，不返回深度。

        输入点的第三列是**沿光轴的轴向深度 z**（mm，与深度图同一口径），
        不是到光心的距离；本函数只用它做透视除法。需要深度时直接取输入的
        第三列，不要期待这里再返回一份。
        """
        p = np.atleast_2d(np.asarray(pts_cam, dtype=float))
        z = p[:, 2]
        safe = np.where(np.abs(z) < 1e-12, np.nan, z)
        u = p[:, 0] / safe * self.fx + self.cx
        v = p[:, 1] / safe * self.fy + self.cy
        return u, v

    def to_row(self) -> dict[str, float | int]:
        return {"fx": self.fx, "fy": self.fy, "cx": self.cx, "cy": self.cy,
                "width": self.width, "height": self.height}


def backproject(depth_mm: np.ndarray, intr: Intrinsics, valid: np.ndarray | None = None
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """深度图 → 相机系点云。

    参数
    ----
    depth_mm : (H, W) float，沿光轴的深度，mm；无效像素可为 0 / inf / nan。
    valid    : (H, W) bool，有效掩码；给 None 时按 ``depth>0 且有限`` 判定。

    返回
    ----
    pts  : (N, 3) 相机系点，mm；整帧无有效像素时返回 (0, 3) 空数组
    u, v : (N,) 对应像素坐标
    """
    depth = np.asarray(depth_mm, dtype=float)
    if depth.shape != (intr.height, intr.width):
        raise ValueError(f"深度图尺寸 {depth.shape} 与内参 ({intr.height}, {intr.width}) 不符")
    if valid is None:
        valid = np.isfinite(depth) & (depth > 0)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(depth) & (depth > 0)

    vv, uu = np.nonzero(valid)
    z = depth[vv, uu]
    x = (uu - intr.cx) / intr.fx * z
    y = (vv - intr.cy) / intr.fy * z
    pts = np.column_stack([x, y, z])
    return pts, uu.astype(float), vv.astype(float)


def depth_sigma_from_model(sigma_fn, depth_mm: np.ndarray, incidence_deg: np.ndarray) -> np.ndarray:
    """按噪声模型逐像素给深度方向 1σ；``sigma_fn(z_mm, incidence_deg)`` 由 noise 模块提供。"""
    return np.asarray(sigma_fn(depth_mm, incidence_deg), dtype=float)


def transform_points(T: Transform, pts: np.ndarray) -> np.ndarray:
    return T.apply(pts)


def transform_normals(T: Transform, normals: np.ndarray) -> np.ndarray:
    """法向只受旋转影响；返回单位向量。"""
    n = T.apply_dirs(normals)
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    norm[norm < 1e-12] = 1.0
    return n / norm


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    n = np.where(n < 1e-12, 1.0, n)
    return v / n


def angles_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """两组向量的夹角（度），输入按行给出。"""
    a = unit(np.atleast_2d(a))
    b = unit(np.atleast_2d(b))
    cos = np.clip(np.sum(a * b, axis=1), -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def orient_outward(normals: np.ndarray, point_to_camera: np.ndarray) -> np.ndarray:
    """统一法向朝外（外部观测约定：外法向指向相机）。

    ``point_to_camera`` 是从**表面点指向相机**的方向（未单位化也可，按行
    广播）。法向与它点积为**负**说明法向背离相机，需要翻转；点积为正则
    保持。这样 ``orient_outward([[0,0,1]], [[0,0,1]])`` 保持 ``+z``（相机在
    法向一侧），而法向为 ``-z`` 时翻到 ``+z``。

    规范里这条是硬要求（草案 §8 第 8 条：法向符号不统一会让后续计算全部出错）。
    注意它定义的是"朝相机"的外法向，适用于单视角外部观测；背面观测或
    双视角融合需另按几何外侧约定处理。
    """
    n = unit(np.atleast_2d(normals))
    d = unit(np.atleast_2d(point_to_camera))
    flip = np.sum(n * d, axis=1) < 0
    n[flip] *= -1.0
    return n
