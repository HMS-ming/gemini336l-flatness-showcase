"""Orbbec 深度相机取流适配（Gemini 336L）。

本模块**只在真正取流时才 import pyorbbecsdk**，其余代码路径不依赖它——
这样没装 SDK 的机器上，合成链路、处理链与测试都能正常跑。

取流四步（与官方示例一致，API 见 `pyorbbecsdk` 2.x）::

    pipe = ob.Pipeline(device)
    cfg = ob.Config(); cfg.enable_stream(ob.OBStreamType.DEPTH_STREAM)
    pipe.start(cfg)
    frames = pipe.wait_for_frames(1000)   # → DepthFrame

深度值 = 像素值 × ``depth.get_depth_scale()``，单位 mm；有效像素为正值。
内参用 ``pipeline.get_camera_param().depth_intrinsic`` 取**当前流**
（不同分辨率的内参不同，必须按实际档位取，不能写死）。

对应规划：W1.1 最小验证、W2.1 内参、W3.3 深度噪声模型的第一批真实数据。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .camera import Intrinsics


class OrbbecUnavailable(RuntimeError):
    """没装 pyorbbecsdk 或没有可用设备。"""


def _sdk():
    try:
        import pyorbbecsdk as ob  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        raise OrbbecUnavailable(
            "导入 pyorbbecsdk 失败。先按官方教程安装 SDK（PyPI: pyorbbecsdk2，"
            f"导入名为 pyorbbecsdk）。原始错误：{exc}") from exc
    return ob


# ---------------------------------------------------------------- 设备枚举


def list_devices() -> list[dict[str, Any]]:
    """列出已连接的 Orbbec 设备（型号、序列号、固件、接口、SDK 版本）。"""
    ob = _sdk()
    ctx = ob.Context()
    dev_list = ctx.query_devices()
    out: list[dict[str, Any]] = []
    for i in range(dev_list.get_count()):
        dev = dev_list.get_device_by_index(i)
        info = dev.get_device_info()
        out.append({
            "index": i,
            "name": str(info.get_name()),
            "serial": str(info.get_serial_number()),
            "pid": int(info.get_pid()),
            "vid": int(info.get_vid()),
            "uid": str(info.get_uid()),
            "firmware": str(info.get_firmware_version()),
            "connection": str(info.get_connection_type()),
            "sdk_version": str(ob.get_version()),
        })
    return out


# ---------------------------------------------------------------- 取流


@dataclass
class DepthCapture:
    """一次取流会话的结果：深度帧栈 + 内参 + 设备信息。"""

    acq_id: str
    depth_stack: np.ndarray          # (N, H, W) float32，mm；无效为 0
    timestamps_us: list[int]
    intrinsics: Intrinsics
    device: dict[str, Any]
    depth_scale: float
    depth_mode: str = ""
    exposure_us: float = float("nan")
    note: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def valid_stack(self) -> np.ndarray:
        return self.depth_stack > 0

    @property
    def valid_ratio(self) -> float:
        v = self.valid_stack
        return float(v.mean()) if v.size else float("nan")

    def median_depth_mm(self) -> float:
        d = self.depth_stack[self.valid_stack]
        return float(np.median(d)) if d.size else float("nan")

    # -- 落盘：与合成采集共用“raw/<acq_id>/”的约定，只是多帧存成栈 --
    def save(self, root: str | Path) -> Path:
        root = Path(root)
        d = root / "raw" / self.acq_id
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "depth_stack.npy", self.depth_stack.astype(np.float32))
        np.save(d / "valid_stack.npy", self.valid_stack)
        meta = {
            "acq_id": self.acq_id,
            "source": "orbbec",
            "synthetic": None,
            "n_frames": int(self.depth_stack.shape[0]),
            "shape": [int(self.depth_stack.shape[1]), int(self.depth_stack.shape[2])],
            "intrinsics": self.intrinsics.to_row(),
            "depth_scale_mm": float(self.depth_scale),
            "depth_mode": self.depth_mode,
            "exposure_us": self.exposure_us,
            "timestamps_us": [int(t) for t in self.timestamps_us],
            "device": self.device,
            "note": self.note,
            "raw_path": f"raw/{self.acq_id}",
            "extra": self.extra,
        }
        (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
        return d

    @classmethod
    def load(cls, root: str | Path, acq_id: str) -> "DepthCapture":
        root = Path(root)
        d = root / "raw" / acq_id
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        row = meta["intrinsics"]
        intr = Intrinsics(fx=float(row["fx"]), fy=float(row["fy"]), cx=float(row["cx"]),
                          cy=float(row["cy"]), width=int(row["width"]),
                          height=int(row["height"]))
        return cls(acq_id=acq_id,
                   depth_stack=np.load(d / "depth_stack.npy").astype(np.float32),
                   timestamps_us=list(meta.get("timestamps_us", [])),
                   intrinsics=intr, device=meta.get("device", {}),
                   depth_scale=float(meta.get("depth_scale_mm", 1.0)),
                   depth_mode=meta.get("depth_mode", ""),
                   exposure_us=float(meta.get("exposure_us", float("nan"))),
                   note=meta.get("note", ""), extra=meta.get("extra", {}))


class OrbbecSource:
    """一台相机的取流器。用作上下文管理器，退出时自动停流并还原临时设置。"""

    def __init__(self, serial: str | None = None, index: int = 0,
                 width: int | None = None, height: int | None = None,
                 fps: int | None = None, *,
                 depth_unit_mm: float | None = None,
                 preset: str | None = None,
                 laser_control: int | None = None,
                 min_depth_mm: float = 100.0,
                 max_depth_mm: float = 10000.0,
                 restore_on_close: bool = True):
        self.serial = serial
        self.index = index
        #: 目标分辨率/帧率；None 表示用设备默认档。内参随档位变化，必须一起取。
        self.width = width
        self.height = height
        self.fps = fps
        self.depth_unit_mm = depth_unit_mm
        self.preset = preset
        self.laser_control = laser_control
        self.min_depth_mm = float(min_depth_mm)
        self.max_depth_mm = float(max_depth_mm)
        self.restore_on_close = bool(restore_on_close)
        self.profile: dict[str, Any] = {}
        self._ob = None
        self._dev = None
        self._pipeline = None
        self.info: dict[str, Any] = {}
        self.intrinsics: Intrinsics | None = None
        self.depth_scale: float = 1.0
        self.transform_d2c: dict[str, Any] | None = None
        self._saved_state: dict[str, Any] = {}

    def _read_temperature(self) -> dict[str, Any]:
        if self._dev is None:
            return {}
        try:
            temp = self._dev.get_temperature()
            out = {}
            for name in dir(temp):
                if name.endswith("_temperature"):
                    val = float(getattr(temp, name))
                    if np.isfinite(val):
                        out[name] = round(val, 2)
            return out
        except Exception:  # noqa: BLE001
            return {}

    def _start_depth_pipeline(self) -> None:
        ob = self._ob
        cfg = ob.Config()
        if self.width is None and self.height is None:
            cfg.enable_stream(ob.OBStreamType.DEPTH_STREAM)
        else:
            # 该绑定只接受 (stream_type, width, height, fps, format) 这种展开参数，
            # 不接受 StreamProfile 对象（pyorbbecsdk 2.1.x 实测）
            cfg.enable_video_stream(ob.OBStreamType.DEPTH_STREAM,
                                    int(self.width or 0), int(self.height or 0),
                                    int(self.fps or 0))
        self._pipeline.start(cfg)

    @staticmethod
    def _extract_transform_d2c(cam_param) -> dict[str, Any] | None:
        try:
            tr = cam_param.transform
            rot_raw = getattr(tr, "rot", None)
            trans_raw = getattr(tr, "transform", getattr(tr, "trans", None))
            if rot_raw is None or trans_raw is None:
                return None
            R = np.asarray(rot_raw, dtype=float).reshape(3, 3)
            t = np.asarray(trans_raw, dtype=float).reshape(3)
            t_norm = float(np.linalg.norm(t))
            cos_a = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
            rot_deg = float(np.degrees(np.arccos(cos_a)))
            # SDK 仅在同时开启深度与彩色双流时填充真实机内变换；单流时返回全零平移与单位阵，
            # 不可把全零占位当真实外参写进标定文件。
            if t_norm < 1e-6 and rot_deg < 1e-6:
                return None
            return {
                "R": R.tolist(),
                "t_mm": t.tolist(),
                "t_norm_mm": t_norm,
                "rot_angle_deg": rot_deg,
                "note": "出厂 OBCameraParam.transform（双流实读，含旋转，不可近似为纯平移）",
            }
        except Exception:  # noqa: BLE001
            return None

    # -- 打开 / 关闭 --
    def open(self) -> "OrbbecSource":
        ob = _sdk()
        self._ob = ob
        ctx = ob.Context()
        dev_list = ctx.query_devices()
        if dev_list.get_count() == 0:
            raise OrbbecUnavailable("没有枚举到 Orbbec 设备：查 USB 口（要用 USB3）、线缆与上电")
        dev = None
        for i in range(dev_list.get_count()):
            cand = dev_list.get_device_by_index(i)
            d_info = cand.get_device_info()
            if self.serial is None or str(d_info.get_serial_number()) == self.serial:
                dev = cand
                self.index = i
                break
        if dev is None:
            raise OrbbecUnavailable(f"没有序列号为 {self.serial!r} 的设备")
        self._dev = dev
        info = dev.get_device_info()
        self.info = {
            "name": str(info.get_name()),
            "serial": str(info.get_serial_number()),
            "firmware": str(info.get_firmware_version()),
            "connection": str(info.get_connection_type()),
            "pid": int(info.get_pid()),
            "sdk_version": str(ob.get_version()),
        }

        # 记录并在需要时临时调整预设、深度单位与激光开关
        self._saved_state = {}
        try:
            self._saved_state["preset"] = str(dev.get_current_preset_name())
        except Exception:  # noqa: BLE001
            pass
        unit_prop = getattr(ob.OBPropertyID, "OB_PROP_DEPTH_UNIT_FLEXIBLE_ADJUSTMENT_FLOAT", None)
        laser_prop = getattr(ob.OBPropertyID, "OB_PROP_LASER_CONTROL_INT", None)
        if unit_prop is not None:
            try:
                self._saved_state["depth_unit_mm"] = float(dev.get_float_property(unit_prop))
            except Exception:  # noqa: BLE001
                pass
        if laser_prop is not None:
            try:
                self._saved_state["laser_control"] = int(dev.get_int_property(laser_prop))
            except Exception:  # noqa: BLE001
                pass

        if self.preset is not None:
            dev.load_preset(self.preset)
            time.sleep(0.3)
        if self.depth_unit_mm is not None and unit_prop is not None:
            dev.set_float_property(unit_prop, float(self.depth_unit_mm))
            time.sleep(0.2)
        if self.laser_control is not None and laser_prop is not None:
            dev.set_int_property(laser_prop, int(self.laser_control))
            time.sleep(0.2)

        self._pipeline = ob.Pipeline(dev)
        self._start_depth_pipeline()
        # 内参必须按**当前流**取
        cam_param = self._pipeline.get_camera_param()
        di = cam_param.depth_intrinsic
        self.intrinsics = Intrinsics(fx=float(di.fx), fy=float(di.fy), cx=float(di.cx),
                                     cy=float(di.cy), width=int(di.width),
                                     height=int(di.height))
        self.transform_d2c = self._extract_transform_d2c(cam_param)
        return self

    def close(self) -> None:
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            except Exception:  # noqa: BLE001
                pass
            self._pipeline = None
        if self._dev is not None and self.restore_on_close and self._ob is not None:
            ob = self._ob
            changed = (self.preset is not None or self.depth_unit_mm is not None
                       or self.laser_control is not None)
            if changed:
                try:
                    unit_prop = getattr(ob.OBPropertyID, "OB_PROP_DEPTH_UNIT_FLEXIBLE_ADJUSTMENT_FLOAT", None)
                    laser_prop = getattr(ob.OBPropertyID, "OB_PROP_LASER_CONTROL_INT", None)
                    if self.depth_unit_mm is not None and unit_prop is not None and "depth_unit_mm" in self._saved_state:
                        self._dev.set_float_property(unit_prop, float(self._saved_state["depth_unit_mm"]))
                    if self.laser_control is not None and laser_prop is not None and "laser_control" in self._saved_state:
                        self._dev.set_int_property(laser_prop, int(self._saved_state["laser_control"]))
                    orig_preset = self._saved_state.get("preset")
                    if orig_preset and orig_preset != "Custom":
                        self._dev.load_preset(orig_preset)
                except Exception:  # noqa: BLE001
                    pass

    def __enter__(self) -> "OrbbecSource":
        return self.open()

    def __exit__(self, *exc) -> None:
        self.close()

    # -- 彩色图（标定用）--
    def grab_images(self, n_frames: int = 10, *, out_dir: str | Path,
                    warmup: int = 5, timeout_ms: int = 2000,
                    color_exposure: int | None = None) -> dict:
        """采若干张**彩色 JPG**，用于棋盘格标定。

        为什么不用深度图：深度图上是平板，棋盘格没有纹理起伏，角点检测不到。
        为什么直接写 JPG 字节：这个绑定在 MJPG 档下 get_data() 返回的就是 JPEG 码流，
        原样落盘即可，不需要 cv2 解码（SDK 环境里通常也没装 cv2）。

        同时把出厂彩色内参、8 项畸变系数及深度↔彩色变换 ``transform_d2c``
        一并写入 ``intrinsics_factory.json``，供双机外参标定直接消费。
        """
        if self._pipeline is None:
            raise RuntimeError("先 open() 再 grab_images()")
        ob = self._ob
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self._pipeline.stop()

        ae_prop = getattr(ob.OBPropertyID, "OB_PROP_COLOR_AUTO_EXPOSURE_BOOL", None)
        exp_prop = getattr(ob.OBPropertyID, "OB_PROP_COLOR_EXPOSURE_INT", None)
        orig_ae = None
        if color_exposure is not None and ae_prop is not None and exp_prop is not None:
            try:
                orig_ae = bool(self._dev.get_bool_property(ae_prop))
                self._dev.set_bool_property(ae_prop, False)
                time.sleep(0.1)
                self._dev.set_int_property(exp_prop, int(color_exposure))
                time.sleep(0.1)
            except Exception:  # noqa: BLE001
                orig_ae = None

        cfg = ob.Config()
        cfg.enable_video_stream(ob.OBStreamType.COLOR_STREAM)
        # 同时开启深度流，确保 SDK 返回真实的深度↔彩色出厂变换 transform_d2c（单流会返回全零）
        if self.width is None and self.height is None:
            cfg.enable_stream(ob.OBStreamType.DEPTH_STREAM)
        else:
            cfg.enable_video_stream(ob.OBStreamType.DEPTH_STREAM,
                                    int(self.width or 0), int(self.height or 0),
                                    int(self.fps or 0))
        self._pipeline.start(cfg)
        try:
            for _ in range(max(0, warmup)):
                self._pipeline.wait_for_frames(timeout_ms)
            saved, fmt, size = 0, "", None
            tries = 0
            while saved < n_frames and tries < n_frames * 10 + 20:
                tries += 1
                fs = self._pipeline.wait_for_frames(timeout_ms)
                if fs is None:
                    continue
                frame = fs.get_color_frame()
                if frame is None:
                    continue
                w, h = frame.get_width(), frame.get_height()
                fmt = str(ob.convert_format_to_string(frame.get_format()))
                data = np.frombuffer(frame.get_data(), dtype=np.uint8)
                path = out / f"{saved:02d}.jpg"
                data.tofile(str(path))
                saved += 1
                size = (w, h)
            param = self._pipeline.get_camera_param()
            ri = param.rgb_intrinsic
            rd = param.rgb_distortion
            rgb_dist = [float(getattr(rd, k, 0.0))
                        for k in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")]
            intr = {"fx": float(ri.fx), "fy": float(ri.fy), "cx": float(ri.cx),
                    "cy": float(ri.cy), "width": int(ri.width), "height": int(ri.height),
                    "dist_coeffs": rgb_dist}
            tr_d2c = self._extract_transform_d2c(param) or self.transform_d2c
            depth_intr = self.intrinsics.to_row() if self.intrinsics is not None else None
            (out / "intrinsics_factory.json").write_text(
                json.dumps({"rgb_intrinsic": intr, "format": fmt,
                            "depth_intrinsic": depth_intr,
                            "transform_d2c": tr_d2c,
                            "color_exposure": color_exposure,
                            "device": self.info,
                            "note": "彩色出厂内参（含 8 项畸变 k1,k2,p1,p2,k3..k6 OpenCV 序）及深度↔彩色出厂变换"},
                           ensure_ascii=False, indent=2), encoding="utf-8")
            return {"images": saved, "format": fmt, "size": size,
                    "rgb_intrinsic": intr, "transform_d2c": tr_d2c, "dir": str(out)}
        finally:
            self._pipeline.stop()
            if orig_ae is not None and ae_prop is not None:
                try:
                    self._dev.set_bool_property(ae_prop, orig_ae)
                except Exception:  # noqa: BLE001
                    pass
            self._start_depth_pipeline()

    def warm_depth(self, *, seconds: float, min_frames: int) -> dict[str, Any]:
        """Discard depth frames for a timed warm-up; callers supervise SDK process timeout."""
        if self._pipeline is None:
            raise RuntimeError("先 open() 再进行深度预热")
        start = time.monotonic()
        initial_temp = self._read_temperature()
        discarded = 0
        while time.monotonic() - start < seconds or discarded < min_frames:
            frames = self._pipeline.wait_for_frames(1000)
            if frames is not None and frames.get_depth_frame() is not None:
                discarded += 1
        return {
            "seconds": time.monotonic() - start,
            "discarded_depth_frames": discarded,
            "temperature_before_C": initial_temp,
            "temperature_after_C": self._read_temperature(),
        }

    # -- 抓帧 --
    def grab(self, n_frames: int = 1, *, warmup: int = 5, timeout_ms: int = 1000,
             acq_id: str = "", note: str = "", record_host_timing: bool = False) -> DepthCapture:
        """连续取 ``n_frames`` 帧有效深度，剔除 raw=0/65535 及越界值后存成栈。"""
        if self._pipeline is None or self.intrinsics is None:
            raise RuntimeError("先 open() 再 grab()")
        ob = self._ob
        temp_before = self._read_temperature()

        # 预热：启动初期可能只出彩色或出空帧，必须先丢几帧
        for _ in range(max(0, warmup)):
            self._pipeline.wait_for_frames(timeout_ms)

        frames: list[np.ndarray] = []
        stamps: list[int] = []
        host_stamps: list[int] = []
        mode = ""
        exposure = float("nan")
        raw_65535_total = 0
        out_of_range_total = 0
        tries = 0
        while len(frames) < n_frames and tries < n_frames * 10 + 20:
            tries += 1
            fs = self._pipeline.wait_for_frames(timeout_ms)
            if fs is None:
                continue
            depth = fs.get_depth_frame()
            if depth is None:
                continue
            if record_host_timing:
                host_stamps.append(time.monotonic_ns())
            w, h = depth.get_width(), depth.get_height()
            scale = float(depth.get_depth_scale())
            raw = np.frombuffer(depth.get_data(), dtype=np.uint16, count=w * h).reshape(h, w)
            overflow_mask = raw == 65535
            raw_65535_total += int(overflow_mask.sum())
            z = raw.astype(np.float32) * scale
            # 先按 raw 剔除 0 和 65535（避免 depth_unit=0.1 mm 时 6553.5 mm 混入有效量程），
            # 再按工作量程裁剪
            bad = (raw == 0) | overflow_mask | (z < self.min_depth_mm) | (z > self.max_depth_mm)
            out_of_range_total += int(((raw > 0) & ~overflow_mask & ((z < self.min_depth_mm) | (z > self.max_depth_mm))).sum())
            z = np.where(bad, np.float32(0.0), z)
            frames.append(z)
            stamps.append(int(depth.get_timestamp()))
            self.profile = {"width": int(w), "height": int(h)}
            self.depth_scale = scale
            try:
                mode = str(self._dev.get_current_depth_mode_name())
            except Exception:  # noqa: BLE001
                mode = ""
            try:
                exposure = float(depth.get_exposure())
            except Exception:  # noqa: BLE001
                pass

        if not frames:
            raise RuntimeError("没有取到任何深度帧：检查设备是否被别的程序占用（OrbbecViewer）")

        temp_after = self._read_temperature()
        extra: dict[str, Any] = {
            "timestamp_unit": "ms",
            "range_mm": [self.min_depth_mm, self.max_depth_mm],
            "raw_65535_filtered_count": int(raw_65535_total),
            "out_of_range_filtered_count": int(out_of_range_total),
            "temperature_before_C": temp_before,
            "temperature_after_C": temp_after,
            "transform_d2c": self.transform_d2c,
        }
        if record_host_timing:
            extra["frame_host_monotonic_ns"] = host_stamps
        try:
            extra["preset_name"] = str(self._dev.get_current_preset_name())
        except Exception:  # noqa: BLE001
            pass
        for key, pname, kind in [
            ("noise_removal_filter", "OB_PROP_DEPTH_NOISE_REMOVAL_FILTER_BOOL", "bool"),
            ("laser_control", "OB_PROP_LASER_CONTROL_INT", "int"),
            ("depth_unit_prop_mm", "OB_PROP_DEPTH_UNIT_FLEXIBLE_ADJUSTMENT_FLOAT", "float"),
        ]:
            prop = getattr(ob.OBPropertyID, pname, None)
            if prop is not None:
                try:
                    extra[key] = getattr(self._dev, f"get_{kind}_property")(prop)
                except Exception:  # noqa: BLE001
                    pass

        return DepthCapture(
            acq_id=acq_id or f"{time.strftime('%Y%m%d_%H%M%S')}_{self.info['serial'][-4:]}",
            depth_stack=np.stack(frames, axis=0),
            timestamps_us=stamps,
            intrinsics=self.intrinsics,
            device=self.info,
            depth_scale=self.depth_scale,
            depth_mode=mode,
            exposure_us=exposure,
            note=note,
            extra=extra,
        )
