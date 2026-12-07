"""真机取流：从已连接的 Gemini 336L 采一组重复深度帧，并给出噪声初值。

用法（必须在装了 pyorbbecsdk 的环境里跑）::

    python scripts\\capture_gemini.py --list
    python scripts\\capture_gemini.py --frames 30 --out data --acq-id 20261120_DESK_P1_V1_01
    python scripts\\capture_gemini.py --frames 30 --report-only data\\raw\\20261120_DESK_P1_V1_01

只依赖 numpy：这个环境的 pandas / matplotlib 可能没装，而取流只需要 numpy。
先用 `--report-only` 可以离线重算噪声，不需要相机在线。

产物（与合成采集同一套 raw 约定，多帧存成栈）::

    data/raw/<acq_id>/depth_stack.npy   (N, H, W) float32，mm，无效为 0
    data/raw/<acq_id>/valid_stack.npy   (N, H, W) bool
    data/raw/<acq_id>/meta.json         内参、设备信息、时间戳、深度尺度
    data/raw/<acq_id>/noise_report.json 逐像素重复性、按深度分箱的 σ
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sfa.noise import NoiseModel, repeat_sigma, summarize_repeat  # noqa: E402


def noise_report(cap, *, depth_bin_mm: float = 100.0) -> dict:
    """逐像素重复性 + 按深度分箱的 σ_z(z)（对应草案 §3 Step 1 的最小版本）。"""
    frames = [cap.depth_stack[i] for i in range(cap.depth_stack.shape[0])]
    sigma = repeat_sigma(frames)
    valid_any = np.any(cap.valid_stack, axis=0)

    overall = summarize_repeat(sigma, valid_any)
    median_z = np.nanmedian(np.where(cap.valid_stack, cap.depth_stack, np.nan), axis=0)

    rows: list[dict] = []
    z = median_z[np.isfinite(median_z)]
    s = sigma[np.isfinite(median_z) & np.isfinite(sigma)]
    z_all = median_z.ravel()
    s_all = sigma.ravel()
    m = np.isfinite(z_all) & np.isfinite(s_all)
    z_all, s_all = z_all[m], s_all[m]
    if z_all.size:
        lo, hi = float(np.floor(z_all.min() / depth_bin_mm) * depth_bin_mm), \
            float(np.ceil(z_all.max() / depth_bin_mm) * depth_bin_mm)
        edges = np.arange(lo, hi + depth_bin_mm, depth_bin_mm)
        for a, b in zip(edges[:-1], edges[1:]):
            sel = (z_all >= a) & (z_all < b)
            if sel.sum() < 50:
                continue
            rows.append({
                "z_lo_mm": float(a), "z_hi_mm": float(b),
                "n_px": int(sel.sum()),
                "z_median_mm": float(np.median(z_all[sel])),
                "sigma_median_mm": float(np.median(s_all[sel])),
                "sigma_p95_mm": float(np.percentile(s_all[sel], 95)),
            })

    fit = None
    if len(rows) >= 2:
        zc = np.array([r["z_median_mm"] for r in rows])
        sc = np.array([r["sigma_median_mm"] for r in rows])
        A = np.column_stack([zc ** 2, np.ones_like(zc)])
        coef, *_ = np.linalg.lstsq(A, sc, rcond=None)
        pred = np.maximum(A @ coef, 0.0)
        ss_res = float(np.sum((sc - pred) ** 2))
        ss_tot = float(np.sum((sc - sc.mean()) ** 2))
        fit = {"a": float(coef[0]), "b": float(coef[1]),
               "r2": (1 - ss_res / ss_tot) if ss_tot > 0 else None,
               "form": "sigma_z = a·z² + b（仅正入射附近可用）"}

    return {
        "acq_id": cap.acq_id,
        "n_frames": int(cap.depth_stack.shape[0]),
        "shape": [int(cap.depth_stack.shape[1]), int(cap.depth_stack.shape[2])],
        "valid_ratio_mean": float(cap.valid_ratio),
        "median_depth_mm": float(cap.median_depth_mm()),
        "depth_scale_mm": float(cap.depth_scale),
        "repeatability": overall,
        "depth_bins": rows,
        "sigma_model_fit": fit,
        "note": ("重复性口径：逐像素 1.4826·MAD，至少 2 帧有效；"
                 "按深度分箱的 σ 是噪声模型 σ_z(z,θ) 的距离项初值，"
                 "入射角项需在平板按角度摆位后另测（草案 §3 Step 1 的 5×3 组）"),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Gemini 336L 取流与噪声初值")
    ap.add_argument("--list", action="store_true", help="只列出设备")
    ap.add_argument("--serial", default=None, help="按序列号选设备（两台时必填）")
    ap.add_argument("--index", type=int, default=0, help="按序号选设备（默认 0）")
    ap.add_argument("--frames", type=int, default=30, help="采集帧数（默认 30）")
    ap.add_argument("--width", type=int, default=None, help="深度流宽（省略用设备默认档）")
    ap.add_argument("--height", type=int, default=None, help="深度流高（省略用设备默认档）")
    ap.add_argument("--fps", type=int, default=None, help="深度流帧率（省略用设备默认档）")
    ap.add_argument("--depth-unit", type=float, default=None,
                    help="深度量化单元 mm（如 0.2 或 0.1 解锁亚毫米；省略沿用设备当前值）")
    ap.add_argument("--preset", default=None,
                    help="设备预设名（如 'Default' 或 'High Accuracy'；省略沿用当前）")
    ap.add_argument("--laser", type=int, choices=[0, 1, 2], default=None,
                    help="激光软控开关（0=关 / 1=开；用于双机串行采集防红外互扰）")
    ap.add_argument("--min-depth-mm", type=float, default=100.0, help="有效深度下限 mm（默认 100）")
    ap.add_argument("--max-depth-mm", type=float, default=10000.0, help="有效深度上限 mm（默认 10000）")
    ap.add_argument("--keep-settings", action="store_true",
                    help="退出时不还原 --depth-unit/--preset/--laser 的临时改动")
    ap.add_argument("--warmup", type=int, default=5, help="预热丢帧数")
    ap.add_argument("--out", default=str(ROOT / "data"), help="数据根目录")
    ap.add_argument("--acq-id", default="", help="采集编号；省略则按时间与序列号生成")
    ap.add_argument("--note", default="", help="本次采集备注（摆位、距离、光照）")
    ap.add_argument("--images", type=int, default=0,
                    help="另采 N 张彩色 JPG 供棋盘格标定（存到 --image-dir）")
    ap.add_argument("--image-dir", default="", help="标定图目录，默认 calib_raw/<acq_id>")
    ap.add_argument("--color-exposure", type=int, default=None,
                    help="采标定彩色图时关闭自动曝光并锁定为该曝光值")
    ap.add_argument("--report-only", default=None,
                    help="只对已有 raw/<acq_id> 目录重算噪声（给目录路径）")
    args = ap.parse_args(argv)

    from sfa.orbbec import DepthCapture, OrbbecSource, list_devices

    if args.list:
        for d in list_devices():
            print(f"[{d['index']}] {d['name']}  序列号 {d['serial']}  固件 {d['firmware']}  "
                  f"{d['connection']}  SDK {d['sdk_version']}")
        return 0

    if args.report_only:
        p = Path(args.report_only)
        cap = DepthCapture.load(p.parent.parent, p.name)
        rep = noise_report(cap)
        out = p / "noise_report.json"
        out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        _print_report(rep)
        print(f"\n已写入 {out}")
        return 0

    with OrbbecSource(serial=args.serial, index=args.index,
                      width=args.width, height=args.height, fps=args.fps,
                      depth_unit_mm=args.depth_unit, preset=args.preset,
                      laser_control=args.laser,
                      min_depth_mm=args.min_depth_mm,
                      max_depth_mm=args.max_depth_mm,
                      restore_on_close=not args.keep_settings) as src:
        print(f"设备：{src.info['name']}  序列号 {src.info['serial']}  "
              f"固件 {src.info['firmware']}  {src.info['connection']}  SDK {src.info['sdk_version']}")
        print(f"内参：fx={src.intrinsics.fx:.3f} fy={src.intrinsics.fy:.3f} "
              f"cx={src.intrinsics.cx:.3f} cy={src.intrinsics.cy:.3f} "
              f"{src.intrinsics.width}x{src.intrinsics.height}")
        cap = src.grab(args.frames, warmup=args.warmup, acq_id=args.acq_id, note=args.note)
        print(f"深度尺度：{cap.depth_scale} mm/单位  预设：{cap.extra.get('preset_name', '?')}  "
              f"剔除 raw=65535：{cap.extra.get('raw_65535_filtered_count', 0)} 个样本")
        if args.images > 0:
            img_dir = Path(args.image_dir) if args.image_dir else (ROOT / "calib_raw" / cap.acq_id)
            info = src.grab_images(args.images, out_dir=img_dir,
                                   color_exposure=args.color_exposure)
            print(f"\n标定图：{info['images']} 张 {info['format']} {info['size']} -> {info['dir']}")
            print(f"  出厂彩色内参 fx={info['rgb_intrinsic']['fx']:.2f} "
                  f"cx={info['rgb_intrinsic']['cx']:.2f} cy={info['rgb_intrinsic']['cy']:.2f} "
                  f"（含 8 项畸变与 transform_d2c）")

    out_dir = cap.save(args.out)
    rep = noise_report(cap)
    (out_dir / "noise_report.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    _print_report(rep)
    print(f"\n已保存 {cap.depth_stack.shape[0]} 帧到 {out_dir}")
    return 0


def _print_report(rep: dict) -> None:
    print(f"\n采集 {rep['acq_id']}：{rep['n_frames']} 帧 {rep['shape'][1]}x{rep['shape'][0]}，"
          f"有效像素 {rep['valid_ratio_mean']:.3f}，中位深度 {rep['median_depth_mm']:.1f} mm")
    r = rep["repeatability"]
    print(f"逐像素重复性：中位 {r.get('median_mm', float('nan')):.3f} mm，"
          f"RMS {r.get('rms_mm', float('nan')):.3f} mm，P95 {r.get('p95_mm', float('nan')):.3f} mm")
    for row in rep["depth_bins"]:
        print(f"  深度 {row['z_lo_mm']:6.0f}–{row['z_hi_mm']:6.0f} mm："
              f"σ 中位 {row['sigma_median_mm']:.3f} mm（{row['n_px']} px）")
    fit = rep.get("sigma_model_fit")
    if fit:
        print(f"拟合 σ_z = {fit['a']:.3e}·z² + {fit['b']:.3f} mm，R²={fit['r2']}")


if __name__ == "__main__":
    raise SystemExit(main())
