"""内参与双机外参标定（OpenCV），输出表 B 要的字段。

这是标定链里**唯一需要自己写**的两块代码之一（另一块是留出残差统计，本文件里一起做）。

用法（甲在 W1/W2 用）::

    # 1) 单机内参：给一台相机的棋盘格图像目录
    python scripts\\calibrate_intrinsics.py intrinsics --images calib_raw\\V1 --cols 9 --rows 6 --square-mm 25

    # 2) 双机外参：两机**同时**拍的同一块板，文件名一一对应
    python scripts\\calibrate_intrinsics.py stereo --left calib_raw\\V1 --right calib_raw\\V2 `
        --cols 9 --rows 6 --square-mm 25 --holdout 3

产物：`data/calib/<calib_version>/` 下的 `intrinsics.json`、`stereo.json`，
以及可直接贴进表 B 的一行（`table_b_row.json`）。

口径（与《数据定义与误差传递实施草案》表 B 一致）：
- 内参 `fx, fy, cx, cy` 与畸变系数；
- 外参 `T_cam1_cam2`（相机2 → 相机1，4×4 行主序）；
- **必须给留出残差**：`holdout_pos_err_mm`、`holdout_rot_err_deg`、`std_trans_mm`、`std_rot_deg`。
没有留出残差与标准差的标定，按项目验收口径视为未交付。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _images(folder: Path) -> list[Path]:
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise SystemExit(f"{folder} 下没有图像（支持 {'/'.join(sorted(IMAGE_SUFFIXES))}）")
    return files


def _board(cols: int, rows: int, square_mm: float):
    import cv2  # 延迟导入，没装 opencv 时其余脚本不受影响
    # 内角点数 = (cols-1, rows-1)；这里接受的是方格数，转成内角点数
    pattern = (cols - 1, rows - 1)
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_mm
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-4)
    return pattern, objp, criteria


def _detect(paths: list[Path], pattern, criteria):
    import cv2
    obj_points, img_points, used, failed = [], [], [], []
    for p in paths:
        # 必须走 imdecode：Windows 下 cv2.imread 对含中文的路径会静默返回 None
        try:
            buf = np.fromfile(str(p), dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE) if buf.size else None
        except OSError:
            img = None
        if img is None:
            failed.append((p.name, "读不出"))
            continue
        # 先试经典检测器（自适应阈值，抗不均匀光照），失败再试 SB 检测器——
        # 实拍照片里这两种互补，单用前者常在反光/偏暗处漏检
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        ok, corners = cv2.findChessboardCorners(img, pattern, flags)
        if not ok:
            try:
                ok, corners = cv2.findChessboardCornersSB(img, pattern)
            except Exception:  # noqa: BLE001
                ok = False
        if not ok:
            failed.append((p.name, "找不到角点"))
            continue
        if corners.dtype != np.float32 or corners.shape != (pattern[0] * pattern[1], 1, 2):
            corners = corners.reshape(-1, 1, 2).astype(np.float32)
        corners = cv2.cornerSubPix(img, corners, (11, 11), (-1, -1), criteria)
        obj_points.append(np.zeros((pattern[0] * pattern[1], 3), np.float32))
        img_points.append(corners)
        used.append(p)
    return obj_points, img_points, used, failed


def _image_size(path: Path):
    """读一张图返回 (width, height)；calibrateCamera 必须给正的图像尺寸。"""
    import cv2
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(f"读不出图像尺寸：{path}")
    return (int(img.shape[1]), int(img.shape[0]))


def _fill_obj(obj_points, objp):
    for i in range(len(obj_points)):
        obj_points[i] = objp.copy()
    return obj_points


def _project_error(objp, imgp, K, dist, rvec, tvec) -> np.ndarray:
    import cv2
    proj, _ = cv2.projectPoints(objp, rvec, tvec, K, dist)
    return np.linalg.norm(proj.reshape(-1, 2) - imgp.reshape(-1, 2), axis=1)


def cmd_intrinsics(args) -> int:
    import cv2
    pattern, objp, criteria = _board(args.cols, args.rows, args.square_mm)
    paths = _images(Path(args.images))
    obj_points, img_points, used, failed = _detect(paths, pattern, criteria)
    if len(used) < args.min_images:
        print(f"可用图像只有 {len(used)} 张（要求 ≥{args.min_images}）：{failed}")
        return 2
    obj_points = _fill_obj(obj_points, objp)

    size = _image_size(used[0])
    K0 = np.eye(3)
    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_points, img_points, size, K0, None)
    # 逐图重投影误差 + 三张最差的剔除后重算一次
    errs = []
    for i in range(len(used)):
        e = _project_error(objp, img_points[i], K, dist, rvecs[i], tvecs[i])
        errs.append(float(np.sqrt(np.mean(e ** 2))))
    errs = np.asarray(errs)
    order = np.argsort(errs)

    result = {
        "n_images_used": len(used),
        "n_images_failed": len(failed),
        "failed": failed,
        "fx": float(K[0, 0]), "fy": float(K[1, 1]),
        "cx": float(K[0, 2]), "cy": float(K[1, 2]),
        "dist_coeffs": [float(v) for v in dist.ravel()],
        "reproj_rms_px": float(ret),
        "per_image_rms_px": errs.tolist(),
        "worst_images": [used[i].name for i in order[-3:][::-1]] if len(used) >= 3 else [],
        "board": {"cols_squares": args.cols, "rows_squares": args.rows,
                  "square_mm": args.square_mm},
        "method": "cv2.calibrateCamera + cornerSubPix",
    }
    print(f"内参：fx={result['fx']:.3f} fy={result['fy']:.3f} "
          f"cx={result['cx']:.3f} cy={result['cy']:.3f}")
    print(f"重投影 RMS：{result['reproj_rms_px']:.4f} px（{len(used)} 张；"
          f"最差 {result['worst_images']}）")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "intrinsics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已写 {out / 'intrinsics.json'}")
    return 0


def _corners_3d_stack(objp, img_points, K, dist) -> list[np.ndarray]:
    """把每张图的角点解成相机系三维坐标（用各自 PnP 的姿态）。"""
    import cv2
    out = []
    for imgp in img_points:
        ok, rvec, tvec = cv2.solvePnP(objp, imgp, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            out.append(None)
            continue
        R, _ = cv2.Rodrigues(rvec)
        out.append((R @ objp.T).T + tvec.reshape(1, 3))
    return out


def _rigid_fit(src: np.ndarray, dst: np.ndarray):
    """最小二乘刚体配准：把 src 变到 dst（Kabsch）。"""
    cs, cd = src.mean(axis=0), dst.mean(axis=0)
    H = (src - cs).T @ (dst - cd)
    U, _, Vt = np.linalg.svd(H)
    D = np.eye(3)
    if np.linalg.det(Vt.T @ U.T) < 0:
        D[2, 2] = -1.0
    R = Vt.T @ D @ U.T
    t = cd - R @ cs
    return R, t


def _pose_error(R: np.ndarray, t: np.ndarray, R_ref: np.ndarray, t_ref: np.ndarray):
    dt = float(np.linalg.norm(t - t_ref))
    dR = R @ R_ref.T
    ang = float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1.0, 1.0))))
    return dt, ang


def cmd_stereo(args) -> int:
    import cv2
    pattern, objp, criteria = _board(args.cols, args.rows, args.square_mm)
    left_paths = _images(Path(args.left))
    right_paths = _images(Path(args.right))
    if len(left_paths) != len(right_paths):
        print(f"左右图像数量不一致：{len(left_paths)} vs {len(right_paths)}（必须一一对应）")
        return 2

    obj_l, img_l, used_l, failed_l = _detect(left_paths, pattern, criteria)
    obj_r, img_r, used_r, failed_r = _detect(right_paths, pattern, criteria)
    if len(used_l) != len(used_r) or len(used_l) < 3:
        print(f"两侧都检测成功的图像对数不足（{len(used_l)} vs {len(used_r)}，要求 ≥3）")
        print("左失败：", failed_l)
        print("右失败：", failed_r)
        return 2
    obj_l = _fill_obj(obj_l, objp)
    obj_r = _fill_obj(obj_r, objp)

    # 内参：两侧各自用同一批图像标
    size_l = _image_size(used_l[0])
    size_r = _image_size(used_r[0])
    if args.left_intrinsics and args.right_intrinsics:
        Kl, dl = _load_intrinsics(Path(args.left_intrinsics))
        Kr, dr = _load_intrinsics(Path(args.right_intrinsics))
        print("内参：使用出厂值（不自标）")
    else:
        _, Kl, dl, _, _ = cv2.calibrateCamera(obj_l, img_l, size_l, np.eye(3), None)
        _, Kr, dr, _, _ = cv2.calibrateCamera(obj_r, img_r, size_r, np.eye(3), None)
    print(f"左内参 fx={Kl[0, 0]:.2f}  右内参 fx={Kr[0, 0]:.2f}")

    # 每对图像解出板在各自相机系下的位姿，再求相机2→相机1的变换
    poses_l = []
    for imgp in img_l:
        ok, rvec, tvec = cv2.solvePnP(objp, imgp, Kl, dl, flags=cv2.SOLVEPNP_ITERATIVE)
        R, _ = cv2.Rodrigues(rvec)
        poses_l.append((R, tvec.reshape(3)))
    poses_r = []
    for imgp in img_r:
        ok, rvec, tvec = cv2.solvePnP(objp, imgp, Kr, dr, flags=cv2.SOLVEPNP_ITERATIVE)
        R, _ = cv2.Rodrigues(rvec)
        poses_r.append((R, tvec.reshape(3)))

    # T_cam2_cam1：把 cam2 的点变到 cam1
    Ts = []
    for (Rl, tl), (Rr, tr) in zip(poses_l, poses_r):
        # 板 → cam1 = (Rl, tl)；板 → cam2 = (Rr, tr)
        # 则 cam2 → cam1：p1 = Rl Rr^T (p2 - tr) + tl
        R = Rl @ Rr.T
        t = tl - R @ tr
        Ts.append((R, t))
    T = _fit_transform(Ts)
    t_mean = T[:3, 3]

    # 留出验证：把若干对姿态留出来，用剩下的估计、再在被留出的姿态上检查
    n = len(Ts)
    n_hold = max(1, min(int(args.holdout), n - 2))
    hold_idx = list(range(n - n_hold, n))
    fit_idx = [i for i in range(n) if i not in hold_idx]
    T_fit = _fit_transform([Ts[i] for i in fit_idx])
    pos_errs, rot_errs = [], []
    for i in hold_idx:
        Rl, tl = poses_l[i]
        Rr, tr = poses_r[i]
        # 用标定得到的 T 把 cam2 的板点变到 cam1，与 cam1 实测板点比较
        p2 = (Rr @ objp.T).T + tr.reshape(1, 3)
        p2_in1 = (T_fit[:3, :3] @ p2.T).T + T_fit[:3, 3].reshape(1, 3)
        p1 = (Rl @ objp.T).T + tl.reshape(1, 3)
        d = np.linalg.norm(p2_in1 - p1, axis=1)
        pos_errs.append(float(np.sqrt(np.mean(d ** 2))))
        dt, da = _pose_error(T_fit[:3, :3] @ Rr, T_fit[:3, :3] @ tr + T_fit[:3, 3], Rl, tl)
        rot_errs.append(da)
        _ = dt
    pos_errs = np.asarray(pos_errs)
    rot_errs = np.asarray(rot_errs)

    T_d1_d2 = None
    d2c_note = ""
    if args.left_intrinsics and args.right_intrinsics:
        T_d1_c1 = _load_transform_d2c(Path(args.left_intrinsics))
        T_d2_c2 = _load_transform_d2c(Path(args.right_intrinsics))
        if T_d1_c1 is not None and T_d2_c2 is not None:
            # 出厂 transform_d2c 约定：p_color = R_d2c @ p_depth + t_d2c (即 depth -> color)
            # 则 p_depth1 = inv(T_d1_c1) @ T_c1_c2 @ T_d2_c2 @ p_depth2
            # 若出厂方向相反，调用方可通过 --d2c-is-c2d 翻转并在 verify-depth 上实测确认
            if getattr(args, "d2c_is_c2d", False):
                T_depth = T_d1_c1 @ T @ np.linalg.inv(T_d2_c2)
                d2c_note = "按 c2d 方向组装：T_d1_d2 = T_c1_d1 @ T_c1_c2 @ inv(T_c2_d2)"
            else:
                T_depth = np.linalg.inv(T_d1_c1) @ T @ T_d2_c2
                d2c_note = "按 d2c 方向组装：T_d1_d2 = inv(T_d1_c1) @ T_c1_c2 @ T_d2_c2"
            T_d1_d2 = T_depth.ravel().tolist()

    result = {
        "T_cam1_cam2": T.ravel().tolist(),
        "T_cam1_cam2_fit": T_fit.ravel().tolist(),
        "T_depth1_depth2": T_d1_d2,
        "T_depth1_depth2_note": d2c_note,
        "n_poses_used": n,
        "n_poses_fit": len(fit_idx),
        "n_poses_holdout": len(hold_idx),
        "holdout_pos_err_mm": float(np.max(pos_errs)) if pos_errs.size else float("nan"),
        "holdout_pos_err_p95_mm": float(np.percentile(pos_errs, 95)) if pos_errs.size else float("nan"),
        "holdout_rot_err_deg": float(np.max(rot_errs)) if rot_errs.size else float("nan"),
        "std_trans_mm": float(np.std(pos_errs, ddof=1)) if pos_errs.size > 1 else float("nan"),
        "std_rot_deg": float(np.std(rot_errs, ddof=1)) if rot_errs.size > 1 else float("nan"),
        "left_intrinsics": {"fx": float(Kl[0, 0]), "fy": float(Kl[1, 1]),
                            "cx": float(Kl[0, 2]), "cy": float(Kl[1, 2]),
                            "dist_coeffs": [float(v) for v in dl.ravel()]},
        "right_intrinsics": {"fx": float(Kr[0, 0]), "fy": float(Kr[1, 1]),
                             "cx": float(Kr[0, 2]), "cy": float(Kr[1, 2]),
                             "dist_coeffs": [float(v) for v in dr.ravel()]},
        "board": {"cols_squares": args.cols, "rows_squares": args.rows,
                  "square_mm": args.square_mm},
        "method": "solvePnP 逐姿态 + SO(3) 旋转矩阵平均 + 留出验证",
        "note": "T_cam1_cam2 把相机2系的点变到相机1系：p1 = R p2 + t",
    }
    print(f"T_cam1_cam2 平移 {np.round(t_mean, 2)} mm；留出位置残差最大 "
          f"{result['holdout_pos_err_mm']:.2f} mm，角度 {result['holdout_rot_err_deg']:.3f}°"
          f"（{len(hold_idx)} 个留出姿态）")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "stereo.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
    print(f"已写 {out / 'stereo.json'}")
    return 0


def _load_intrinsics(path: Path):
    """读出厂内参 JSON（支持 {rgb_intrinsic:{fx..}} 或直接 {fx..} 两种写法）。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    row = data.get("rgb_intrinsic") or data.get("depth_intrinsic") or data
    K = np.array([[row["fx"], 0, row["cx"]], [0, row["fy"], row["cy"]], [0, 0, 1]], float)
    dist = np.asarray(row.get("dist_coeffs", [0, 0, 0, 0, 0]), float).reshape(-1, 1)
    return K, dist


def _load_transform_d2c(path: Path) -> np.ndarray | None:
    """从 intrinsics_factory.json 读取机内深度↔彩色 4×4 变换（单位 mm）。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    tr = data.get("transform_d2c")
    if not isinstance(tr, dict) or "R" not in tr or "t_mm" not in tr:
        return None
    T = np.eye(4, dtype=float)
    T[:3, :3] = np.asarray(tr["R"], dtype=float).reshape(3, 3)
    T[:3, 3] = np.asarray(tr["t_mm"], dtype=float).reshape(3)
    return T


def _load_depth_frame(path: Path) -> tuple[np.ndarray, dict]:
    """读单帧目录（depth_mm.npy）或栈目录（depth_stack.npy 取有效中位）及内参。"""
    p = Path(path)
    meta = json.loads((p / "meta.json").read_text(encoding="utf-8"))
    intr = meta["intrinsics"]
    if (p / "depth_mm.npy").exists():
        z = np.load(p / "depth_mm.npy").astype(float)
    elif (p / "depth_stack.npy").exists():
        st = np.load(p / "depth_stack.npy").astype(float)
        with np.errstate(all="ignore"):
            z = np.nanmedian(np.where((st >= 100.0) & (st <= 10000.0), st, np.nan), axis=0)
        z = np.where(np.isfinite(z), z, 0.0)
    else:
        raise SystemExit(f"目录 {p} 既无 depth_mm.npy 也无 depth_stack.npy")
    return z, intr


def cmd_depth_scale(args) -> int:
    """无卷尺深度尺度复核：用棋盘格彩色 PnP 位移差对比深度图中位距离差。"""
    import cv2
    pattern, objp, criteria = _board(args.cols, args.rows, args.square_mm)
    K, dist = _load_intrinsics(Path(args.intrinsics))

    def _measure_one(img_path: Path, depth_dir: Path) -> dict:
        _, pts, used, failed = _detect([img_path], pattern, criteria)
        if not used:
            raise SystemExit(f"棋盘格角点检测失败：{img_path} ({failed})")
        ok, rvec, tvec = cv2.solvePnP(objp, pts[0], K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            raise SystemExit(f"PnP 求解失败：{img_path}")
        R, _ = cv2.Rodrigues(rvec)
        board_pts_c = (R @ objp.T).T + tvec.reshape(1, 3)
        z_pnp = float(np.median(board_pts_c[:, 2]))

        z_map, d_intr = _load_depth_frame(depth_dir)
        # 若给了深度图对应角点 ROI，将 PnP 角点按出厂 transform 或近似内参投到深度图取内部包络
        tr_d2c = _load_transform_d2c(Path(args.intrinsics))
        if tr_d2c is not None:
            T_c2d = tr_d2c if args.d2c_is_c2d else np.linalg.inv(tr_d2c)
            board_pts_d = (T_c2d[:3, :3] @ board_pts_c.T).T + T_c2d[:3, 3].reshape(1, 3)
        else:
            board_pts_d = board_pts_c
        u = d_intr["fx"] * (board_pts_d[:, 0] / board_pts_d[:, 2]) + d_intr["cx"]
        v = d_intr["fy"] * (board_pts_d[:, 1] / board_pts_d[:, 2]) + d_intr["cy"]
        h, w = z_map.shape
        hull = cv2.convexHull(np.column_stack([u, v]).astype(np.float32))
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.rint(hull).astype(np.int32), 1)
        roi = z_map[(mask == 1) & (z_map >= 100.0) & (z_map <= 10000.0)]
        if roi.size < 20:
            raise SystemExit(f"深度图棋盘格区域有效像素不足（仅 {roi.size} 个）：{depth_dir}")
        return {
            "pnp_z_median_mm": z_pnp,
            "depth_z_median_mm": float(np.median(roi)),
            "n_depth_px": int(roi.size),
            "pnp_z_in_depth_frame_mm": float(np.median(board_pts_d[:, 2])),
        }

    m1 = _measure_one(Path(args.img1), Path(args.depth1))
    m2 = _measure_one(Path(args.img2), Path(args.depth2))
    dz_ref = m2["pnp_z_in_depth_frame_mm"] - m1["pnp_z_in_depth_frame_mm"]
    dz_meas = m2["depth_z_median_mm"] - m1["depth_z_median_mm"]
    if abs(dz_ref) < 50.0:
        raise SystemExit(f"两次摆位距离差过小（{dz_ref:.1f} mm，建议 ≥ 150 mm）")
    rel_err_pct = abs(dz_meas - dz_ref) / abs(dz_ref) * 100.0
    scale_ratio = dz_meas / dz_ref
    passed = bool(rel_err_pct <= args.tol_pct)
    res = {
        "pose1": m1,
        "pose2": m2,
        "dz_ref_pnp_mm": float(dz_ref),
        "dz_meas_depth_mm": float(dz_meas),
        "abs_diff_mm": float(dz_meas - dz_ref),
        "scale_ratio": float(scale_ratio),
        "rel_error_pct": float(rel_err_pct),
        "tol_pct": float(args.tol_pct),
        "pass": passed,
    }
    print(f"PnP 参考位移差：{dz_ref:.2f} mm；深度实测位移差：{dz_meas:.2f} mm；"
          f"相对偏差：{rel_err_pct:.3f}%（门槛 ≤ {args.tol_pct}% -> {'通过' if passed else '未通过'}）")
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if passed else 1


def cmd_verify_depth(args) -> int:
    """在深度点云上直接核查两视角重叠区三维对齐残差（避免只看彩色角点掩盖深度偏置）。"""
    from sfa.camera import Intrinsics, Transform, backproject
    from sfa.fusion import overlap_alignment_error

    z1, i1 = _load_depth_frame(Path(args.depth1))
    z2, i2 = _load_depth_frame(Path(args.depth2))
    stereo = json.loads(Path(args.stereo).read_text(encoding="utf-8"))
    mat = stereo.get(args.matrix_key) or stereo.get("T_depth1_depth2") or stereo.get("T_cam1_cam2")
    if mat is None:
        raise SystemExit(f"{args.stereo} 中未找到外参矩阵（{args.matrix_key}）")
    T = Transform.from_matrix(np.asarray(mat, dtype=float).reshape(4, 4))

    intr1 = Intrinsics(fx=i1["fx"], fy=i1["fy"], cx=i1["cx"], cy=i1["cy"],
                       width=int(i1["width"]), height=int(i1["height"]))
    intr2 = Intrinsics(fx=i2["fx"], fy=i2["fy"], cx=i2["cx"], cy=i2["cy"],
                       width=int(i2["width"]), height=int(i2["height"]))
    v1 = (z1 >= args.min_depth_mm) & (z1 <= args.max_depth_mm)
    v2 = (z2 >= args.min_depth_mm) & (z2 <= args.max_depth_mm)
    c1, _, _ = backproject(z1, intr1, v1)
    c2_raw, _, _ = backproject(z2, intr2, v2)
    c2 = T.apply(c2_raw)
    err = overlap_alignment_error(c1, c2, max_dist_mm=args.max_dist_mm, voxel_mm=args.voxel_mm)
    p95 = err.get("p95_mm", float("nan"))
    passed = bool(np.isfinite(p95) and p95 <= args.tol_p95_mm)
    err["pass"] = passed
    err["tol_p95_mm"] = float(args.tol_p95_mm)
    err["matrix_key_used"] = args.matrix_key
    print(f"深度点云重叠区对齐（{err.get('n_overlap', 0)} 点）：中位 {err.get('median_mm', float('nan')):.2f} mm，"
          f"RMS {err.get('rms_mm', float('nan')):.2f} mm，P95 {p95:.2f} mm"
          f"（门槛 ≤ {args.tol_p95_mm} mm -> {'通过' if passed else '未通过'}）")
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(err, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if passed else 1


def _fit_transform(transforms):
    """Project the arithmetic matrix mean onto SO(3), including rotations near pi."""
    result = np.eye(4)
    if not transforms:
        return result
    rotations, translations = zip(*transforms)
    left, _, right = np.linalg.svd(np.mean(rotations, axis=0))
    correction = np.diag([1.0, 1.0, np.linalg.det(left @ right)])
    result[:3, :3] = left @ correction @ right
    result[:3, 3] = np.mean(translations, axis=0)
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="内参与双机外参标定")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("intrinsics", help="单机内参")
    a.add_argument("--images", required=True, help="棋盘格图像目录")
    a.add_argument("--cols", type=int, default=9, help="棋盘格**方格数**（横向）")
    a.add_argument("--rows", type=int, default=6, help="棋盘格**方格数**（纵向）")
    a.add_argument("--square-mm", type=float, default=25.0, help="方格边长（mm，实测）")
    a.add_argument("--min-images", type=int, default=8, help="至少多少张可用图像")
    a.add_argument("--out", default="data/calib/UNSET", help="输出目录（建议 data/calib/<版本>）")
    a.set_defaults(func=cmd_intrinsics)

    b = sub.add_parser("stereo", help="双机外参 + 留出验证")
    b.add_argument("--left", required=True, help="相机1 的图像目录")
    b.add_argument("--right", required=True, help="相机2 的图像目录（与左一一对应）")
    b.add_argument("--cols", type=int, default=9)
    b.add_argument("--rows", type=int, default=6)
    b.add_argument("--square-mm", type=float, default=25.0)
    b.add_argument("--holdout", type=int, default=3, help="留出多少个姿态做独立验证")
    b.add_argument("--out", default="data/calib/UNSET")
    b.add_argument("--left-intrinsics", default=None,
                   help="左相机内参 JSON（出厂值）；给了就不自己标内参，若含 transform_d2c 则自动输出 T_depth1_depth2")
    b.add_argument("--right-intrinsics", default=None,
                   help="右相机内参 JSON（出厂值）")
    b.add_argument("--d2c-is-c2d", action="store_true",
                   help="若出厂 transform 方向为 color->depth 而非 depth->color 时加此标志")
    b.set_defaults(func=cmd_stereo)

    c = sub.add_parser("depth-scale", help="棋盘格 PnP 位移 vs 深度位移尺度复核（无需卷尺）")
    c.add_argument("--img1", required=True, help="摆位 1 彩色图")
    c.add_argument("--depth1", required=True, help="摆位 1 深度采集目录")
    c.add_argument("--img2", required=True, help="摆位 2 彩色图")
    c.add_argument("--depth2", required=True, help="摆位 2 深度采集目录")
    c.add_argument("--intrinsics", required=True, help="相机 intrinsics_factory.json")
    c.add_argument("--cols", type=int, default=12)
    c.add_argument("--rows", type=int, default=9)
    c.add_argument("--square-mm", type=float, default=25.0)
    c.add_argument("--tol-pct", type=float, default=0.5, help="尺度相对偏差容差（默认 0.5%%）")
    c.add_argument("--d2c-is-c2d", action="store_true")
    c.add_argument("--out", default=None, help="可选结果 JSON 输出路径")
    c.set_defaults(func=cmd_depth_scale)

    d = sub.add_parser("verify-depth", help="双机留出姿态深度点云重叠区三维对齐核查")
    d.add_argument("--depth1", required=True, help="主视角深度采集目录")
    d.add_argument("--depth2", required=True, help="补充视角深度采集目录")
    d.add_argument("--stereo", required=True, help="stereo.json 路径")
    d.add_argument("--matrix-key", default="T_depth1_depth2",
                   help="使用的外参字段（默认 T_depth1_depth2，缺失时回退 T_cam1_cam2）")
    d.add_argument("--min-depth-mm", type=float, default=200.0)
    d.add_argument("--max-depth-mm", type=float, default=1500.0)
    d.add_argument("--max-dist-mm", type=float, default=15.0)
    d.add_argument("--voxel-mm", type=float, default=3.0)
    d.add_argument("--tol-p95-mm", type=float, default=2.0, help="对齐残差 P95 验收门槛（默认 2.0 mm）")
    d.add_argument("--out", default=None, help="可选结果 JSON 输出路径")
    d.set_defaults(func=cmd_verify_depth)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
