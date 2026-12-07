"""State and persistence for the local stereo calibration workbench."""

import base64
import hashlib
import json
import re
import shutil
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import cv2
import numpy as np

from calibrate_intrinsics import _board, _detect, cmd_stereo
from .cameras import Cameras
from .flatness_demo import FlatnessDemos, _UNSET
from .alignment import landmark_pose_result, landmark_selections, summarize_poses, translation_candidate
from .plate_region import detect_plate_region, detect_scale_region
from .plate_tags import TAG_FAMILY, detect_plate_tags
from .geometry import (
    ALIGNMENT_VOXEL_MM, REFINED_ALIGNMENT_VOXEL_MM, HOLDOUT_COUNT, POSE_HINTS, check_pose, compare_scale_planes, measured_scale_offset,
    normal_for_corners, plate_cloud, read_fit_matrix, read_json, scale_offset_diagnostic, scale_plane, write_json,
)

ROLES = ("V1", "V2")
VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}")
COLOR_SEQUENCE = ("holdout_pos_err_mm", "holdout_rot_err_deg",
                  "n_poses_used", "n_poses_fit", "n_poses_holdout")


def _color_and_scale_accepted(stereo, scale):
    quality = (scale or {}).get("result") or {}
    return bool(quality.get("pass") is True and stereo and stereo["n_poses_holdout"] >= 3
                and stereo["holdout_pos_err_mm"] <= 2 and stereo["holdout_rot_err_deg"] <= .5)


def _calibration_accepted(stereo, plate, scale):
    return bool(plate and plate.get("pass") is True and plate.get("validated_pose_count", 0) >= 3
                and _color_and_scale_accepted(stereo, scale) and plate["p95_mm"] <= 2)


class BusyError(ValueError):
    pass


def select_version(value):
    if not isinstance(value, str) or not VERSION.fullmatch(value):
        raise ValueError("请选择有效的标定版本。")
    return value


def settings(payload):
    cols, rows = payload.get("cols"), payload.get("rows")
    square = payload.get("square_mm")
    if type(cols) is not int or type(rows) is not int or not (4 <= cols <= 30 and 4 <= rows <= 30):
        raise ValueError("横向和纵向方格数须为 4–30 的整数。")
    if type(square) not in (int, float) or not 1 <= square <= 100:
        raise ValueError("方格边长须在 1–100 mm 之间。")
    return {"cols": cols, "rows": rows, "square_mm": float(square)}


def regions(payload, *, allow_polygons=False, expected=2):
    boxes = payload.get("rois")
    if not isinstance(boxes, list) or len(boxes) != expected:
        raise ValueError("请在 V1 框出平板内部。" if expected == 1 else "请在两路画面分别框出平板内部。")
    for box in boxes:
        if allow_polygons and isinstance(box, list) and box and isinstance(box[0], list):
            if (not 3 <= len(box) <= 16 or any(
                    not isinstance(point, list) or len(point) != 2 or
                    any(type(v) not in (float, int) or not 0 <= v <= 1 for v in point)
                    for point in box)):
                raise ValueError("自动选区坐标无效，请重新识别。")
            contour = np.asarray(box, dtype=np.float32)
            if (not cv2.isContourConvex(contour) or cv2.contourArea(contour) < .0015
                    or np.min(np.ptp(contour, axis=0)) < .04):
                raise ValueError("自动选区太小或边界无效，请重新框选。")
            continue
        if (not isinstance(box, list) or len(box) != 4
                or any(type(v) not in (float, int) or not 0 <= v <= 1 for v in box)
                or box[2]-box[0] < .04 or box[3]-box[1] < .04):
            raise ValueError("选区太小或超过图像边缘。")
    return boxes


class CalibrationSession:
    #: 本构建只提供对外展示模式；前端据此隐藏研究构建的实验面板。
    showcase_mode = True

    def __init__(self, root, cameras=None):
        self.raw_root = root / "calib_raw"
        self.result_root = root / "data" / "calib"
        self.cameras = cameras or Cameras()
        self.lock = threading.RLock()
        self.frame_changed = threading.Condition(self.lock)
        self.devices = []
        self.serials = []
        self.session = None
        self.board = None
        self.busy = False
        self.job = None
        self.worker = None
        self.preview_on = False
        self.preview_stop = threading.Event()
        self.preview_thread = None
        self.frames = [None, None]
        self.frame_id = 0
        self.message = ""
        self.error = None
        self.stereo = None
        self.plate = None
        self.scale = None
        self.flatness_demos = FlatnessDemos(root)
        self.latest_flatness_demo = self.flatness_demos.current()
        self.flatness_error = None
        self.closed = False

    def _paths(self, version):
        return self.raw_root / version, self.result_root / version

    def history(self):
        versions = set()
        if self.raw_root.is_dir():
            versions.update(p.name for p in self.raw_root.iterdir() if (p / "session.json").is_file())
        if self.result_root.is_dir():
            versions.update(p.name for p in self.result_root.iterdir() if (p / "stereo.json").is_file())
        items = []
        for version in sorted((v for v in versions if VERSION.fullmatch(v)), reverse=True):
            raw, results = self._paths(version)
            try:
                info = json.loads(read_json(raw / "session.json")) if (raw / "session.json").is_file() else None
                color = self._summary(results)
                count = len(info["captures"]) if info else color["n_poses_used"]
                photos = all((raw / role / "01.jpg").is_file() for role in ROLES)
                legacy_checks = [
                    json.loads(read_json(file)) for file in results.glob("depth_holdout_*.json")
                ]
                legacy_depth = None
                if legacy_checks and all("p95_mm" in result for result in legacy_checks):
                    legacy_depth = {
                        "p95_mm": max(result["p95_mm"] for result in legacy_checks),
                        "pass": all(result.get("pass") is True for result in legacy_checks),
                    }
                items.append({"version": version, "completed": count, "stereo": color,
                              "board": info.get("board") if info else None,
                              "depth_trial": bool(info and info.get("depth_trial")),
                              "plate": self._plate_summary(results), "scale": self._scale_summary(results),
                              "fit_matrix": (results / "stereo_fit_only.json").is_file(),
                              "photos": photos,
                              "resumable": info is not None, "legacy_depth": legacy_depth})
            except (OSError, KeyError, TypeError, ValueError):
                continue
        return items

    def history_image(self, version, index):
        raw, _ = self._paths(select_version(version))
        photo = raw / ROLES[index] / "01.jpg"
        return photo.read_bytes() if photo.is_file() else None

    @staticmethod
    def _summary(results):
        file = results / "stereo.json"
        if not file.is_file():
            return None
        data = json.loads(read_json(file))
        return {key: data[key] for key in COLOR_SEQUENCE}

    @staticmethod
    def _alignment_hashes(results):
        matrix, scale = (results / name for name in ("stereo_fit_only.json", "depth_scale_web.json"))
        if not matrix.is_file() or not scale.is_file():
            return None
        return {
            "transform_sha256": hashlib.sha256(matrix.read_bytes()).hexdigest(),
            "scale_sha256": hashlib.sha256(scale.read_bytes()).hexdigest(),
        }

    @staticmethod
    def _plate_summary(results):
        path = results / "alignment_web.json"
        if path.is_file():
            data = json.loads(read_json(path))
            keys = CalibrationSession._alignment_hashes(results)
            current = bool(keys and all(data.get(k) == value for k,value in keys.items()))
            summary = summarize_poses(data["poses"] if current else [])
            if current and not summary["pass"] and summary["last_pose_pass"] is False:
                summary["refinement"] = translation_candidate(data["poses"])
            return {**summary, "current":current}
        old = sorted(results.glob("matte_plate_*.json"))
        if old:
            data = json.loads(read_json(old[-1]))
            return {**summarize_poses([]), "current":False, "p95_mm":data.get("p95_mm")}
        return None

    @staticmethod
    def _scale_summary(out):
        path = out / "depth_scale_web.json"
        if not path.is_file():
            return None
        saved = json.loads(read_json(path))
        result = saved.get("result")
        return {"has_first": True, "result": result, "offset_diagnostic": scale_offset_diagnostic(result)}

    def state(self):
        with self.lock:
            now = time.monotonic()
            feeds = []
            for frame in self.frames:
                if not frame:
                    feeds.append({"live": False, "found": False, "frame_id": None})
                    continue
                is_live = bool(frame.get("at") and now-frame["at"] < 2.5 and self.preview_on and not self.busy)
                detail = {"live": is_live, "found": False}
                for key in ("frame_id", "issue", "queue_ms", "recovering"):
                    if key in frame:
                        detail[key] = frame[key]
                detection = frame.get("detection")
                if (is_live and detection is not None and frame.get("detection_board") is self.board
                        and now-frame["detection_at"] < .6):
                    detail.update(detection)
                feeds.append(detail)
            captures = self.session["captures"] if self.session else []
            quality = check_pose(feeds[0]["normal"], captures) if (
                self.session and feeds[0].get("found")) else None
            calib_ok = _calibration_accepted(self.stereo, self.plate, self.scale)
            return {
                "showcase_mode": self.showcase_mode,
                "devices": self.devices, "serials": self.serials, "preview_on": self.preview_on,
                "busy": self.busy, "job": self.job, "message": self.message, "error": self.error,
                "session": self.session, "feeds": feeds, "quality": quality,
                "stereo": self.stereo, "plate": self.plate, "scale": self.scale,
                "flatness_demo": self.latest_flatness_demo, "flatness_error": self.flatness_error,
                "flatness_dual_ready": self._active_dual_transform()[1] is not None,
                "calibration_accepted": calib_ok,
                "poses": [{"title": title, "instruction": hint,
                           "holdout": index >= len(POSE_HINTS)-HOLDOUT_COUNT}
                          for index, (title, hint) in enumerate(POSE_HINTS)],
            }

    def frame(self, index):
        with self.lock:
            frame = self.frames[index]
            return (frame["jpeg"], str(frame["frame_id"])) if frame and "jpeg" in frame else (None, None)

    def live_frame_after(self, index, after, timeout=.8):
        def paused():
            return self.closed or not self.preview_on or self.busy or self.preview_stop.is_set()

        def available():
            frame = self.frames[index]
            return paused() or bool(frame and frame.get("frame_id", 0) > after
                                    and time.monotonic()-frame["at"] < 2.5)

        with self.frame_changed:
            if not self.frame_changed.wait_for(available, timeout) or paused():
                return None, None
            frame = self.frames[index]
            return frame["jpeg"], str(frame["frame_id"])

    def _ensure_idle(self):
        if self.busy:
            raise BusyError("请等当前操作结束。")

    def _say(self, message):
        with self.lock:
            self.message = message

    def _preview_board(self):
        return self.board if self.session else None

    def _on_frame(self, index, jpeg, captured_at, queue_ms):
        with self.frame_changed:
            self.frame_id += 1
            item = self.frames[index] or {}
            item.update(jpeg=jpeg, frame_id=self.frame_id, at=captured_at, queue_ms=queue_ms,
                        issue=None, recovering=False)
            self.frames[index] = item
            self.frame_changed.notify_all()

    def _on_detection(self, index, result, board, captured_at):
        with self.lock:
            frame = self.frames[index]
            if frame and self.board is board and self.session is not None:
                frame.update(detection=result, detection_at=captured_at, detection_board=board)

    def _on_preview_error(self, index, message, recovering=False):
        with self.lock:
            item = self.frames[index] or {}
            item.update(issue=message, recovering=recovering)
            self.frames[index] = item

    def _preview(self):
        try:
            self.cameras.preview(tuple(self.serials), self.preview_stop, self._on_frame,
                                 self._on_detection, self._on_preview_error, self._preview_board)
        except Exception as exc:
            for index in range(2):
                self._on_preview_error(index, str(exc))

    def _start_preview(self):
        if not self.preview_on or self.closed:
            return
        self.preview_stop.clear()
        self.preview_thread = threading.Thread(target=self._preview, daemon=True)
        self.preview_thread.start()

    def _stop_preview(self):
        with self.frame_changed:
            self.preview_stop.set()
            for frame in self.frames:
                if frame:
                    frame.pop("detection", None)
            self.frame_changed.notify_all()
        preview = self.preview_thread
        if preview is not None:
            preview.join(timeout=12)
            if preview.is_alive():
                raise ValueError("相机暂未释放。请关闭可能占用它的程序，然后重新连接。")
        self.preview_thread = None

    def _start_job(self, name, action, *, pauses_video=True, on_finish=None):
        with self.lock:
            self._ensure_idle()
            self.busy = True
            self.job = name
            self.error = None

            def work():
                preview_ready = False
                try:
                    if pauses_video:
                        self._stop_preview()
                    preview_ready = True
                    action()
                except (Exception, SystemExit) as exc:
                    with self.lock:
                        self.error = str(exc) or "操作失败。"
                        if name == "flatness_demo":
                            self.flatness_error = self.error
                finally:
                    with self.lock:
                        if pauses_video and preview_ready:
                            self._start_preview()
                        self.busy = False
                        self.job = None
                        if on_finish is not None:
                            on_finish()

            self.worker = threading.Thread(target=work, daemon=True)
            self.worker.start()

    def scan(self):
        def scan_devices():
            self._say("正在查找相机。")
            devices = self.cameras.scan()
            with self.lock:
                self.devices = devices
                count = len(devices)
                self.message = f"找到 {count} 台相机。" if count else "没有发现相机，请检查 USB 连接。"
        self._start_job("scan", scan_devices)

    def connect(self, payload):
        serials = payload.get("serials")
        with self.lock:
            self._ensure_idle()
            if (not isinstance(serials, list) or len(serials) != 2
                    or any(not isinstance(value, str) for value in serials) or len(set(serials)) != 2):
                raise ValueError("请选择两台不同的相机。")
            if self.session and self.session["serials"] != serials:
                raise ValueError("当前轮次已绑定这两台相机及主辅顺序。请先退出当前轮次。")
            if not self.session and any(s not in {item["serial"] for item in self.devices} for s in serials):
                raise ValueError("请选择刚扫描到的相机。")

            def connect_devices():
                with self.lock:
                    self.serials = serials
                    self.frames = [None, None]
                    self.preview_on = True
                    self.message = "等待两路彩色画面。"
            self._start_job("connect", connect_devices)

    def disconnect(self):
        def disconnect_devices():
            with self.lock:
                self.preview_on = False
                self.frames = [None, None]
                self.message = "已断开实时预览。"
        self._start_job("disconnect", disconnect_devices)

    def _active_dual_transform(self):
        if not self.session or not _calibration_accepted(self.stereo, self.plate, self.scale):
            return None, None
        version = self.session["version"]
        matrix_file = self.result_root / version / "stereo_fit_only.json"
        if not matrix_file.is_file():
            return None, None
        try:
            payload = json.loads(read_json(matrix_file))
            return version, np.asarray(payload["T_depth1_depth2"], dtype=float).reshape(4, 4)
        except (OSError, ValueError, KeyError, TypeError):
            return None, None

    def flatness_new(self, payload=None):
        note = (payload or {}).get("note", "")
        with self.lock:
            self._ensure_idle()
            self.flatness_error = None
            ver, matrix = self._active_dual_transform()
            self.latest_flatness_demo = self.flatness_demos.create(
                note=note, calib_version=ver, transform_v2_to_v1=matrix
            )
            self.message = "已新建实物平整度检验轮次。"

    def _flatness_color_input(self):
        jpeg = (self.frames[0] or {}).get("jpeg")
        factory = None
        if jpeg and self.session and self.session["serials"][:1] == list(self.serials[:1]):
            raw, _ = self._paths(self.session["version"])
            candidate = raw / "V1" / "intrinsics_factory.json"
            if candidate.is_file():
                factory = candidate
        return jpeg, factory

    def _flatness_board_inputs(self, view_mode):
        if view_mode not in ("V1", "dual"):
            raise ValueError("采集视角须为 V1 或 dual。")
        roles = ROLES if view_mode == "dual" else ("V1",)
        count = len(roles)
        if not self.session or list(self.session["serials"][:count]) != list(self.serials[:count]):
            raise ValueError("请先打开与当前相机对应的标定轮次。")
        raw, _ = self._paths(self.session["version"])
        factories = [raw / role / "intrinsics_factory.json" for role in roles]
        if not all(factory.is_file() for factory in factories):
            raise ValueError("自动框选大板需要所选相机的彩色标定参数。")
        if view_mode == "dual":
            if self._active_dual_transform()[1] is None:
                raise ValueError("请先打开已验收的双机标定轮次，或切换到 V1 单视角。")
            images = self._recent_color_frames()
        else:
            frame = self.frames[0]
            if not frame or not frame.get("jpeg") or time.monotonic() - frame["at"] >= 2.5:
                raise ValueError("请等 V1 实时画面恢复后再继续。")
            images = [frame["jpeg"]]
        return images, factories

    def flatness_board_region(self, payload=None):
        view_mode = (payload or {}).get("view_mode", "V1")
        with self.lock:
            self._ensure_idle()
            if not self.preview_on:
                raise ValueError("请先开启主相机 V1 实时预览。")
            images, factories = self._flatness_board_inputs(view_mode)
        result = detect_plate_region(images, factories)
        return {**result, "jpeg": [base64.b64encode(image).decode("ascii") for image in images]}

    def flatness_baseline(self, payload=None):
        payload = payload or {}
        view_mode = payload.get("view_mode", "V1")
        box = payload.get("box")
        board_face = payload.get("board_face")
        auto_board = payload.get("auto_board") is True or board_face == "back"
        if board_face not in (None, "back") or (auto_board and box is not None):
            raise ValueError("请使用通用板背面的自动选区，或提交手动选区。")
        with self.lock:
            self._ensure_idle()
            if view_mode not in ("V1", "dual"):
                raise ValueError("采集视角须为 V1 或 dual。")
            feeds = self.state()["feeds"]
            if not self.preview_on or not self.serials or not feeds[0].get("live"):
                raise ValueError("请先开启主相机 V1 实时预览。")
            serial_map = {role: self.serials[idx] for idx, role in enumerate(ROLES) if idx < len(self.serials)}
            ver, matrix = self._active_dual_transform()
            if view_mode == "dual":
                if len(serial_map) < 2 or not feeds[1].get("live"):
                    raise ValueError("双视角实物检验需要 V1 和 V2 两路在线。")
                if matrix is None:
                    raise ValueError("当前没有已验收的双机标定外参，请先切用「V1 单视角」或打开已验收标定轮次。")
            color_frame, color_factory = self._flatness_color_input()
            if auto_board:
                images, factories = self._flatness_board_inputs(view_mode)
                color_frame, color_factory = images[0], factories[0]

            def acquire():
                board_selection = None
                if auto_board:
                    self._say("正在确认通用板位置。请保持板和相机不动。")
                    board_selection = detect_plate_region(images, factories)
                result = self.flatness_demos.capture_baseline(
                    self.cameras, serial_map, view_mode, box, self._say,
                    calib_version=ver, transform_v2_to_v1=matrix,
                    color_frame=color_frame, color_factory=color_factory,
                    board_selection=board_selection,
                )
                with self.lock:
                    self.latest_flatness_demo = result
                    self.message = "已用通用板测量区建立基线。" if board_selection else "已建立平板基线参考面。"

            self.flatness_error = None
            self.message = "正在暂停彩色预览，准备采集空台面平板基线。"
            self._start_job("flatness_demo", acquire)

    def flatness_baseline_roi(self, payload):
        payload = payload or {}
        with self.lock:
            self._ensure_idle()
            self.flatness_error = None
            result = self.flatness_demos.update_baseline_roi(payload.get("session_id"), payload.get("box"))
            self.latest_flatness_demo = result
            self.message = "已更新平板基线选区。"

    def flatness_specimen(self, payload=None):
        payload = payload or {}
        view_mode = payload.get("view_mode", "V1")
        name = payload.get("name", "待测板件")
        tolerance = payload.get("tolerance_mm", 1.0)
        thickness = payload.get("nominal_thickness_mm")
        with self.lock:
            self._ensure_idle()
            if view_mode not in ("V1", "dual"):
                raise ValueError("采集视角须为 V1 或 dual。")
            feeds = self.state()["feeds"]
            if not self.preview_on or not self.serials or not feeds[0].get("live"):
                raise ValueError("请先开启主相机 V1 实时预览。")
            serial_map = {role: self.serials[idx] for idx, role in enumerate(ROLES) if idx < len(self.serials)}
            _, matrix = self._active_dual_transform()
            if view_mode == "dual":
                if len(serial_map) < 2 or not feeds[1].get("live"):
                    raise ValueError("双视角实物检验需要 V1 和 V2 两路在线。")
                if matrix is None and not (self.latest_flatness_demo or {}).get("transform_v2_to_v1"):
                    raise ValueError("当前没有已验收的双机外参，请改用 V1 单视角。")
            color_frame, color_factory = self._flatness_color_input()

            def acquire():
                result = self.flatness_demos.capture_specimen(
                    self.cameras, serial_map, view_mode, name, float(tolerance),
                    None if thickness in (None, "") else float(thickness),
                    self._say, transform_v2_to_v1=matrix,
                    color_frame=color_frame, color_factory=color_factory,
                )
                with self.lock:
                    self.latest_flatness_demo = result
                    self.message = f"已完成样件「{name}」平整度检验。"

            self.flatness_error = None
            self.message = "正在暂停彩色预览，准备采集待测实物板件。"
            self._start_job("flatness_demo", acquire)

    def flatness_specimen_roi(self, payload):
        payload = payload or {}
        with self.lock:
            self._ensure_idle()
            self.flatness_error = None
            tol = payload.get("tolerance_mm")
            if "nominal_thickness_mm" in payload:
                thick = payload.get("nominal_thickness_mm")
                nominal_thickness_mm = None if thick in (None, "") else float(thick)
            else:
                nominal_thickness_mm = _UNSET
            result = self.flatness_demos.update_specimen_roi(
                payload.get("session_id"),
                payload.get("item_id"),
                box=payload.get("box"),
                tolerance_mm=None if tol in (None, "") else float(tol),
                nominal_thickness_mm=nominal_thickness_mm,
            )
            self.latest_flatness_demo = result
            self.message = "已更新板面检验选区与图表。"

    def flatness_specimen_auto_box(self, payload):
        payload = payload or {}
        with self.lock:
            self._ensure_idle()
            self.flatness_error = None
            tol = payload.get("tolerance_mm")
            if "nominal_thickness_mm" in payload:
                thick = payload.get("nominal_thickness_mm")
                nominal_thickness_mm = None if thick in (None, "") else float(thick)
            else:
                nominal_thickness_mm = _UNSET
            result = self.flatness_demos.auto_box_specimen(
                payload.get("session_id"),
                payload.get("item_id"),
                tolerance_mm=None if tol in (None, "") else float(tol),
                nominal_thickness_mm=nominal_thickness_mm,
            )
            self.latest_flatness_demo = result
            self.message = "已按相对基线高度自动框选待测板并重算图表。"

    def flatness_delete(self, payload):
        payload = payload or {}
        with self.lock:
            self._ensure_idle()
            self.flatness_error = None
            result = self.flatness_demos.delete_specimen(payload.get("session_id"), payload.get("item_id"))
            self.latest_flatness_demo = result
            self.message = "已删除该条样件检验记录。"

    def new(self, payload):
        board = settings(payload)
        with self.lock:
            self._ensure_idle()
            if self.session is not None:
                raise ValueError("请先退出当前轮次。")
            if len(self.serials) != 2 or not self.preview_on:
                raise ValueError("请先连接两台相机。")
            version = datetime.now().strftime("%Y-%m-%d_web_%H%M%S_%f")
            data = {"version": version, "serials": self.serials.copy(), "board": board, "captures": []}
            raw, _ = self._paths(version)
            write_json(raw / "session.json", data)
            self.session = data
            self.board = _board(**board)
            self.stereo = self.plate = self.scale = None
            self.error = None
            self.message = "新轮次已就绪。先采一组平放的棋盘。"

    def leave(self):
        with self.lock:
            self._ensure_idle()
            self.session = self.board = self.stereo = self.plate = self.scale = None
            self.error = None
            self.message = "当前轮次已退出，已保存的照片可从历史记录继续。"

    def resume(self, payload):
        version = select_version(payload.get("version"))
        with self.lock:
            self._ensure_idle()
            if self.session is not None:
                raise ValueError("请先退出当前轮次。")
            raw, out = self._paths(version)
            if not (raw / "session.json").is_file():
                raise ValueError("这轮只有历史结果，无法继续采集。")
            data = json.loads(read_json(raw / "session.json"))
            for item in data["captures"]:
                if any(not (raw / role / item["filename"]).is_file() for role in ROLES):
                    raise ValueError("有已登记的照片缺失，请检查该轮的原始文件。")
            if self.preview_on and data["serials"] != self.serials:
                raise ValueError("先断开当前预览，再继续使用不同相机的历史轮次。")
            self.session = data
            if not self.preview_on:
                self.serials = data["serials"].copy()
            self.board = _board(**settings(data["board"]))
            self.stereo = self._summary(out)
            self.plate = self._plate_summary(out)
            self.scale = self._scale_summary(out)
            self.error = None
            self.message = "已恢复采集进度。"

    def capture(self):
        with self.lock:
            self._ensure_idle()
            if not self.session or not self.preview_on or self.serials != self.session["serials"]:
                raise ValueError("请先连接两台相机，启动或恢复一轮标定。")
            if len(self.session["captures"]) >= len(POSE_HINTS):
                raise ValueError("本轮棋盘照片已采齐。")
            self._start_job("capture", self._capture)

    def _capture(self):
        data = self.session
        raw, _ = self._paths(data["version"])
        pattern, points, criteria = self.board
        photos, factories, normals = [], [], []
        with tempfile.TemporaryDirectory(prefix="pending-", dir=raw) as scratch:
            for role, serial in zip(ROLES, data["serials"]):
                self._say(f"正在拍 {role}。请保持棋盘不动。")
                photo, factory, camera = self.cameras.capture_board(serial, Path(scratch) / role)
                _, corners, used, _ = _detect([photo], pattern, criteria)
                if not used:
                    raise ValueError(f"{role} 没有找到完整棋盘。请检查入镜、遮挡和反光。")
                photos.append(photo)
                factories.append(factory)
                normals.append(normal_for_corners(corners[0], points, camera))
            quality = check_pose(normals[0], data["captures"])
            if quality["issue"]:
                raise ValueError(quality["issue"])
            index = len(data["captures"]) + 1
            filename = f"{index:02}.jpg"
            # Check both stream profiles before writing the pair.
            for role, factory in zip(ROLES, factories):
                existing = raw / role / factory.name
                if existing.is_file() and not self._same_factory(existing, factory):
                    raise ValueError(f"{role} 的彩色档位或机内外参已变化。请退出并新建一轮。")
            for role, photo, factory in zip(ROLES, photos, factories):
                folder = raw / role
                folder.mkdir(exist_ok=True)
                shutil.copyfile(photo, folder / filename)
                if not (folder / factory.name).is_file():
                    shutil.copyfile(factory, folder / factory.name)
            entry = {"filename": filename, "normal": normals[0].tolist(),
                     "tilt_deg": quality["tilt_deg"], "separation_deg": quality["separation_deg"]}
            with self.lock:
                updated = {**data, "captures": [*data["captures"], entry]}
                write_json(raw / "session.json", updated)
                self.session = updated
                # Existing preview frames show the pose just stored. Clear old guidance.
                self.frames = [None, None]
        if index == len(POSE_HINTS):
            with self.lock:
                self.job = "solve"
            self._solve()
        else:
            self._say(f"已保存第 {index} 对。可以移动棋盘。")

    @staticmethod
    def _same_factory(a, b):
        left, right = (json.loads(read_json(path)) for path in (a, b))
        return all(left.get(k) == right.get(k) for k in ("rgb_intrinsic", "depth_intrinsic", "transform_d2c"))

    def solve(self):
        with self.lock:
            self._ensure_idle()
            if not self.session or len(self.session["captures"]) != len(POSE_HINTS):
                raise ValueError("请先完成本轮的全部棋盘姿态。")
            if self.session.get("depth_trial"):
                raise ValueError("试用轮次已固定棋盘外参。需要重新解算时，请回到原轮次。")
            self._start_job("solve", self._solve, pauses_video=False)

    def _solve(self):
        data = self.session
        raw, out = self._paths(data["version"])
        self._say("正在用前 7 对求解，并用最后 3 对验证。")
        with tempfile.TemporaryDirectory(prefix="solve-", dir=raw) as scratch:
            left, right = [Path(scratch) / role for role in ROLES]
            for directory, role in zip((left, right), ROLES):
                directory.mkdir()
                for item in data["captures"]:
                    name = item["filename"]
                    shutil.copyfile(raw / role / name, directory / name)
            left_factory, right_factory = [raw / role / "intrinsics_factory.json" for role in ROLES]
            settings = SimpleNamespace(**data["board"], left=left, right=right, out=Path(scratch) / "out",
                                       holdout=HOLDOUT_COUNT, left_intrinsics=left_factory,
                                       right_intrinsics=right_factory, d2c_is_c2d=False)
            if cmd_stereo(settings):
                raise ValueError("解算没有通过输入检查，请检查该轮的棋盘照片。")
            stereo = json.loads(read_json(settings.out / "stereo.json"))
            if stereo["n_poses_used"] != len(POSE_HINTS):
                raise ValueError("解算没有使用完整的十对图像。")
            matrix = read_fit_matrix(stereo, left_factory, right_factory)
            write_json(out / "stereo_fit_only.json", {
                "T_depth1_depth2": matrix.ravel().tolist(),
                "T_cam1_cam2_fit": stereo["T_cam1_cam2_fit"], "n_poses_fit": stereo["n_poses_fit"],
                "unit": "mm", "direction": "V2 depth to V1 depth",
            })
            write_json(out / "stereo.json", stereo)
        with self.lock:
            self.stereo = self._summary(out)
            self.plate = self._plate_summary(out)
            self.message = "彩色外参已保存。下一步可复核两台相机的深度尺度。"

    def _quality_paths(self):
        if not self.session or not self.stereo or not self.preview_on or self.serials != self.session["serials"]:
            raise ValueError("请先完成彩色外参并开启两路实时预览。")
        return self._paths(self.session["version"])

    def _scale_paths(self, payload):
        self._ensure_idle()
        raw, out = self._quality_paths()
        if payload.get("version", self.session["version"]) != self.session["version"]:
            raise ValueError("标定轮次已切换，请重新框选。")
        if self.session.get("depth_trial"):
            raise ValueError("试用轮次已固定深度尺度。需要重做时，请回到原轮次。")
        stage = payload.get("stage")
        if stage not in ("a", "b"):
            raise ValueError("请选择尺度复核位置 A 或 B。")
        face_a = None
        if stage == "b":
            saved = out / "depth_scale_web.json"
            if not saved.is_file():
                raise ValueError("请先采集位置 A。")
            face_a = json.loads(read_json(saved))["a"].get("face")
        return raw, out, stage, face_a

    @staticmethod
    def _scale_region(raw, images, board, face):
        factories = [raw / role / "intrinsics_factory.json" for role in ROLES]
        result = detect_scale_region(images, factories, board, face=face)
        regions(result, allow_polygons=True)
        return result

    def find_scale_region(self, payload):
        with self.lock:
            raw, _, _, face_a = self._scale_paths(payload)
            images, board = self._recent_color_frames(), self.board
        return self._scale_region(raw, images, board, face_a)

    def measure_scale(self, payload):
        face = payload.get("face")
        if face not in (None, "front", "back"):
            raise ValueError("请选择棋盘面或定位码面。")
        selected = regions(payload) if face is None else None
        with self.lock:
            raw, out, stage, face_a = self._scale_paths(payload)
            nominal = measured_scale_offset(payload.get("nominal_mm")) if stage == "b" else None
            if face is not None and face_a is not None and face != face_a:
                raise ValueError("位置 B 请沿用位置 A 的同一面。")
            images = self._recent_color_frames() if face is not None else None
            board = self.board

            def acquire():
                rois = selected
                if face is not None:
                    self._say(f"正在确认位置 {stage.upper()} 的板面选区。")
                    rois = self._scale_region(raw, images, board, face)["rois"]
                self._measure_scale(raw, out, rois, stage, nominal, face=face)

            self._start_job("scale", acquire)

    @staticmethod
    def _quality_profile(path, factory):
        info = json.loads(read_json(path / "meta.json"))
        device = json.loads(read_json(factory))
        intrinsic = device.get("depth_intrinsic")
        if info["device"]["serial"] != device["device"]["serial"] or (intrinsic and any(
            abs(float(intrinsic[key])-float(info["intrinsics"][key])) > .001
            for key in ("fx", "fy", "cx", "cy", "width", "height")
        )):
            raise ValueError("深度相机或取流档位与标定时不一致。")
        return {
            "serial": info["device"]["serial"], "depth_scale_mm": info["depth_scale_mm"],
            "mode": info.get("depth_mode"),
            "settings": {key: info.get("extra", {}).get(key) for key in
                         ("preset_name", "laser_control", "noise_removal_filter")},
        }

    def _measure_scale(self, raw, out, rois, stage, nominal, *, face=None):
        current = out / "depth_scale_web.json"
        previous = json.loads(read_json(current)) if stage == "b" else None
        captures, planes, profiles = [], [], []
        batch = f"SCALE_{stage.upper()}_{uuid4().hex[:12]}"
        for role, serial, roi in zip(ROLES, self.serials, rois):
            self._say(f"正在采集位置 {stage.upper()} · {role}。请保持平板固定。")
            acq_id = f"{batch}_{role}"
            factory = raw / role / "intrinsics_factory.json"
            path = self.cameras.capture_plate(serial, raw, acq_id, progress=self._say)
            profiles.append(self._quality_profile(path, factory))
            planes.append(scale_plane(plate_cloud(path, roi, factory)))
            captures.append(acq_id)
        observation = {"planes": planes, "profiles": profiles, "raw": captures, "rois": rois}
        if face is not None:
            observation["face"] = face
        if stage == "a":
            data = {"a": observation, "result": None}
        else:
            if previous["a"]["profiles"] != profiles:
                raise ValueError("两个位置的深度档位、激光或滤波不一致，请恢复 A 时的设置。")
            data = {"a": previous["a"], "b": observation,
                    "result": compare_scale_planes(previous["a"]["planes"], planes, nominal)}
        write_json(out / f"depth_scale_{batch.lower()}.json", data)
        write_json(current, data)
        with self.lock:
            self.scale = self._scale_summary(out)
            self.plate = self._plate_summary(out)
            self.message = ("已保存位置 A。保持板面平行，沿垂直板面的方向移动，用量具测移动距离，再采 B。"
                            if stage == "a" else "已保存两点深度尺度复核。")

    def _recent_color_frames(self):
        if not all(frame and frame.get("jpeg") and time.monotonic()-frame["at"] < 2.5
                   for frame in self.frames):
            raise ValueError("请等两路实时画面恢复后再继续。")
        return [frame["jpeg"] for frame in self.frames]

    def _plate_preview(self):
        self._ensure_idle()
        raw, out = self._quality_paths()
        if not self.scale or not (self.scale["result"] or {}).get("pass"):
            raise ValueError("请先通过两点深度尺度复核。")
        return raw, out, self._recent_color_frames()

    def find_plate_landmarks(self, payload):
        rois = regions(payload)
        with self.lock:
            raw, _, images = self._plate_preview()
            if payload.get("version") != self.session["version"]:
                raise ValueError("标定轮次已切换，请重新框选。")
        factories = [raw / role / "intrinsics_factory.json" for role in ROLES]
        return {"landmarks": detect_plate_tags(images, factories, rois)}

    def find_plate_region(self, payload):
        with self.lock:
            raw, _, images = self._plate_preview()
            if payload.get("version") != self.session["version"]:
                raise ValueError("标定轮次已切换，请重新识别选区。")
        return self._alignment_region(raw, images)

    @staticmethod
    def _alignment_region(raw, images):
        factories = [raw / role / "intrinsics_factory.json" for role in ROLES]
        result = detect_plate_region(images, factories, for_alignment=True)
        regions(result, allow_polygons=True)
        return result

    def measure_plate(self, payload):
        method = payload.get("landmark_source", "manual")
        auto_region = payload.get("auto_region") is True
        if method not in ("manual", TAG_FAMILY):
            raise ValueError("请选择手动标记或自动定位码。")
        if auto_region and method != TAG_FAMILY:
            raise ValueError("自动框选需使用 A、B 定位码。")
        rois = None if auto_region else regions(payload)
        clicks = landmark_selections(payload.get("landmarks"), rois) if method == "manual" else None
        with self.lock:
            raw, out, images = self._plate_preview()
            if method == TAG_FAMILY:
                if payload.get("version") != self.session["version"]:
                    raise ValueError("标定轮次已切换，请重新框选。")
                if auto_region:
                    result = self._alignment_region(raw, images)
                    rois, clicks = result["rois"], result["landmarks"]
                else:
                    factories = [raw / role / "intrinsics_factory.json" for role in ROLES]
                    clicks = detect_plate_tags(images, factories, rois)
            self._start_job("plate", lambda: self._measure_plate(raw, out, rois, clicks, images, method))

    def reset_plate(self):
        with self.lock:
            self._ensure_idle()
            if not self.session:
                raise ValueError("请先打开标定轮次。")
            _, out = self._paths(self.session["version"])
            path = out / "alignment_web.json"
            if path.is_file():
                path.rename(out / f"alignment_archive_{uuid4().hex[:12]}.json")
            self.plate = self._plate_summary(out)
            self.message = "已归档前轮对齐复核。请重新采集三个不同法向的姿态。"

    def _measure_plate(self, raw, out, rois, clicks, images, method):
        scale_file = out / "depth_scale_web.json"
        profile = json.loads(read_json(scale_file))["a"]["profiles"]
        calibration = json.loads(read_json(out / "stereo_fit_only.json"))
        matrix = np.asarray(calibration["T_depth1_depth2"]).reshape(4,4)
        voxel_mm = calibration.get("alignment_voxel_mm", ALIGNMENT_VOXEL_MM)
        if type(voxel_mm) not in (int, float) or voxel_mm not in (REFINED_ALIGNMENT_VOXEL_MM, ALIGNMENT_VOXEL_MM):
            raise ValueError("标定文件中的点云降采样间距无效。")
        hashes = self._alignment_hashes(out)
        current = out / "alignment_web.json"
        poses = []
        prior = json.loads(read_json(current)) if current.is_file() else None
        if prior and all(prior.get(k) == value for k,value in hashes.items()):
            poses = prior["poses"]
        key = uuid4().hex[:12]
        observations = out / "alignment_frames" / key
        observations.mkdir(parents=True)
        points, factories, raw_ids = [], [], []
        for role, serial, roi, expected, image in zip(ROLES, self.serials, rois, profile, images):
            self._say(f"正在采 {role} 的平板深度。请保持平板固定。")
            acq_id = f"ALIGN_{key}_{role}"
            path = self.cameras.capture_plate(serial, raw, acq_id, progress=self._say)
            factory = raw / role / "intrinsics_factory.json"
            if self._quality_profile(path, factory) != expected:
                raise ValueError("当前深度设置与尺度复核时不一致。")
            points.append(plate_cloud(path, roi, factory))
            factories.append(factory)
            raw_ids.append(acq_id)
            (observations / f"{role}.jpg").write_bytes(image)
        result = landmark_pose_result(points, factories, clicks, matrix, voxel_mm=voxel_mm)
        roi_source = "a3_common_region" if isinstance(rois[0][0], list) else "manual"
        poses.append({"id":key, "rois":rois, "raw":raw_ids, "landmark_source":method, "roi_source":roi_source, **result})
        if prior and not all(prior.get(k) == value for k,value in hashes.items()):
            current.rename(out / f"alignment_archive_{uuid4().hex[:12]}.json")
        write_json(current, {**hashes, "poses":poses, "summary":summarize_poses(poses)})
        with self.lock:
            self.plate = self._plate_summary(out)
            self.message = ("三种独立姿态已通过对齐验收。" if self.plate["pass"] else
                            "本姿态已保存。请检查结果，再选择另一个倾斜方向复核。")

    def close(self):
        with self.frame_changed:
            self.closed = True
            self.preview_on = False
            self.preview_stop.set()
            self.frame_changed.notify_all()
        if self.worker and self.worker.is_alive():
            self.worker.join(timeout=15)
        if self.preview_thread and self.preview_thread.is_alive():
            self.preview_thread.join(timeout=4)
