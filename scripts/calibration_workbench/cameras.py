"""Orbbec adapter for the local calibration workbench."""

import json
import os
from pathlib import Path
import subprocess
from queue import Empty, Full, Queue
import sys
import tempfile
import threading
import time

import cv2
import numpy as np

from calibrate_intrinsics import _load_intrinsics
from .geometry import normal_for_corners, read_json
from sfa.orbbec import OrbbecSource, _sdk, list_devices


PREVIEW_STALL_SECONDS = 3.0
PREVIEW_RETRY_SECONDS = 1.0
DEPTH_WORKER_TIMEOUT = 19
DEPTH_RETRY_SECONDS = 2.0


def _depth_worker_message(output):
    if isinstance(output, bytes):
        output = output.decode("utf-8", errors="replace")
    for line in reversed((output or "").splitlines()):
        if line.startswith("DEPTH_STAGE "):
            return "（" + line.removeprefix("DEPTH_STAGE ") + "）"
    return ""


class Cameras:
    scan = staticmethod(list_devices)

    @staticmethod
    def preview(serials, stop, on_frame, on_detection, on_error, board):
        ob = _sdk()
        context = ob.Context()
        open_lock = threading.Lock()
        threads = []
        try:
            for index, serial in enumerate(serials):
                pending = Queue(maxsize=1)
                reader = threading.Thread(target=Cameras._maintain_preview, daemon=True,
                                          args=(ob, context, open_lock, serial, stop, pending, index, on_frame, on_error))
                detector = threading.Thread(target=Cameras._check_preview, daemon=True,
                                            args=(stop, pending, index, on_detection, board))
                reader.start()
                detector.start()
                threads.extend((reader, detector))
            stop.wait()
        finally:
            for thread in threads:
                thread.join()

    @staticmethod
    def _maintain_preview(ob, context, open_lock, serial, stop, pending, index, on_frame, on_error):
        while not stop.is_set():
            stage = "连接"
            try:
                # Serialize SDK startup, but let each reader own and stop its own pipeline.
                with open_lock:
                    if stop.is_set():
                        return
                    devices = context.query_devices()
                    device = devices.get_device_by_serial_number(serial)
                    pipeline, camera = Cameras._open_preview(ob, device)
                stage = "取流"
                try:
                    Cameras._read_preview(pipeline, camera, stop, pending, index, on_frame)
                finally:
                    pipeline.stop()
            except Exception as exc:
                if not stop.is_set():
                    on_error(index, f"彩色{stage}中断，正在重新查找相机。{exc}", True)
            stop.wait(PREVIEW_RETRY_SECONDS)

    @staticmethod
    def _open_preview(ob, device):
        pipeline = ob.Pipeline(device)
        profiles = pipeline.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
        profile = profiles.get_video_stream_profile(1280, 720, ob.OBFormat.MJPG, 15)
        intrinsic = profile.get_intrinsic()
        distortion = profile.get_distortion()
        K = np.array([[intrinsic.fx, 0, intrinsic.cx],
                      [0, intrinsic.fy, intrinsic.cy], [0, 0, 1]], dtype=float)
        dist = np.array([getattr(distortion, name, 0) for name in
                         ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")])
        config = ob.Config()
        config.enable_stream(profile)
        pipeline.start(config)
        return pipeline, (K, dist)

    @staticmethod
    def _read_preview(pipeline, camera, stop, pending, index, on_frame):
        last_valid_at = time.monotonic()
        problem = "未收到彩色帧"
        while not stop.is_set():
            if time.monotonic() - last_valid_at >= PREVIEW_STALL_SECONDS:
                raise TimeoutError(f"持续 {PREVIEW_STALL_SECONDS:g} 秒没有可用画面。{problem}")
            try:
                frames = pipeline.wait_for_frames(100)
                color = frames.get_color_frame() if frames else None
                if color is None or stop.is_set():
                    problem = "未收到彩色帧"
                    continue
                captured_at = time.monotonic()
                received_at = getattr(color, "get_system_timestamp_us", lambda: 0)()
                queue_ms = (time.time_ns()/1000 - received_at)/1000
                if not received_at or not -5 <= queue_ms <= 5000:
                    queue_ms = None
                elif queue_ms > 200:
                    problem = "SDK 队列中的彩色帧已过期"
                    continue
                jpeg = np.frombuffer(color.get_data(), dtype=np.uint8).tobytes()
                if not jpeg.startswith(b"\xff\xd8"):
                    raise ValueError("彩色流未返回 MJPG 图像。")
            except Exception as exc:
                problem = str(exc)
                stop.wait(.05)
                continue
            last_valid_at = captured_at
            on_frame(index, jpeg, captured_at, None if queue_ms is None else max(0., queue_ms))
            latest = (jpeg, captured_at, camera)
            try:
                pending.put_nowait(latest)
            except Full:
                try:
                    pending.get_nowait()
                except Empty:
                    pass
                pending.put_nowait(latest)

    @staticmethod
    def _check_preview(stop, pending, index, on_detection, board):
        while not stop.is_set():
            try:
                jpeg, captured_at, camera = pending.get(timeout=.1)
            except Empty:
                continue
            pattern = board()
            if pattern is not None:
                try:
                    source = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                    if source is None:
                        result = {"found": False}
                    else:
                        height, width = source.shape[:2]
                        reduced = cv2.resize(source, (640, 360), interpolation=cv2.INTER_AREA)
                        result = Cameras._detect_preview(reduced, width, height, camera, pattern)
                except (cv2.error, ValueError):
                    result = {"found": False}
                if not stop.is_set():
                    on_detection(index, result, pattern, captured_at)
            stop.wait(.20)

    @staticmethod
    def _detect_preview(image, width, height, camera, board):
        if board is None:
            return {"found": False}
        pattern, points, criteria = board
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        ok, corners = cv2.findChessboardCorners(
            gray, pattern, cv2.CALIB_CB_FAST_CHECK | cv2.CALIB_CB_ADAPTIVE_THRESH)
        if not ok:
            return {"found": False}
        corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)
        h, w = gray.shape
        native = corners * np.array([width/w, height/h], dtype=np.float32)
        normal = normal_for_corners(native, points, camera)
        cols, rows = pattern
        outline = corners.reshape(-1, 2)[[0, cols-1, cols*rows-1, cols*(rows-1)]]
        return {"found": True, "normal": normal.tolist(), "outline": (outline/[w, h]).tolist()}

    @staticmethod
    def capture_board(serial, folder):
        with OrbbecSource(serial=serial) as source:
            info = source.grab_images(1, out_dir=folder, warmup=15)
        photo = folder / "00.jpg"
        factory = folder / "intrinsics_factory.json"
        if info["images"] != 1 or not photo.is_file() or not factory.is_file():
            raise ValueError("这台相机没有保存有效的彩色图或出厂内参。")
        data = json.loads(read_json(factory))
        if data["device"]["serial"] != serial:
            raise ValueError("出厂内参中的相机序列号与选定设备不一致。")
        return photo, factory, _load_intrinsics(factory)

    @staticmethod
    def capture_plate(serial, root, capture_id, progress=None):
        """Warm up in two short SDK processes and publish a complete capture."""
        return Cameras._capture_plate_groups(serial, root, (capture_id,), progress)[0]

    @staticmethod
    def capture_plate_batch(serial, root, capture_ids, progress=None):
        """Collect disjoint bursts after one warm-up cycle, under the same watchdog."""
        if len(capture_ids) not in (2, 3) or len(set(capture_ids)) != len(capture_ids):
            raise ValueError("共用预热仅支持互不重复的两组或三组采集。")
        return Cameras._capture_plate_groups(serial, root, capture_ids, progress)

    @staticmethod
    def _capture_plate_groups(serial, root, capture_ids, progress):
        progress = progress or (lambda _: None)
        capture_id = capture_ids[0]
        shared = len(capture_ids) > 1
        raw_root = root / "raw"
        raw_root.mkdir(parents=True, exist_ok=True)
        scripts = Path(__file__).resolve().parents[1]
        env = os.environ.copy()
        paths = [str(scripts), env.get("PYTHONPATH")]
        env["PYTHONPATH"] = os.pathsep.join(path for path in paths if path)
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        with tempfile.TemporaryDirectory(prefix="depth-", dir=raw_root) as scratch:
            scratch = Path(scratch).resolve()
            segments = []
            for number in (1, 2):
                progress(f"相机 {serial} · 深度预热第 {number}/2 段（≥10 秒）。请保持平板不动。")
                for attempt in (1, 2):
                    attempt_root = scratch / f"segment-{number}-{attempt}"
                    attempt_root.mkdir()
                    args = [sys.executable, "-B", "-X", "utf8", "-m",
                            "calibration_workbench.depth_worker", serial, str(attempt_root), capture_id, str(number)]
                    if shared and number == 2:
                        args.extend(["--extra-ids", *capture_ids[1:]])
                    try:
                        proc = subprocess.run(args, capture_output=True, text=True, encoding="utf-8",
                                              errors="replace", timeout=DEPTH_WORKER_TIMEOUT, creationflags=flags,
                                              cwd=scripts.parent, env=env)
                    except subprocess.TimeoutExpired as exc:
                        failure = f"第 {number} 段深度取流超时{_depth_worker_message(exc.stdout)}"
                    else:
                        if proc.returncode == 0:
                            break
                        lines = proc.stderr.strip().splitlines()
                        detail = lines[-1] if lines else "深度进程异常退出"
                        failure = f"第 {number} 段深度取流失败{_depth_worker_message(proc.stdout)}。{detail}"
                    if attempt == 2:
                        raise ValueError(f"相机 {serial} {failure}。自动重试仍未完成，请保持平板位置，检查连接后重新采集。")
                    progress(f"相机 {serial} {failure}。即将重试一次，请保持平板不动。")
                    time.sleep(DEPTH_RETRY_SECONDS)
                record = json.loads(read_json(attempt_root / f"warmup_{number}.json"))
                if record["seconds"] < 10 or record["discarded_depth_frames"] < 300:
                    raise ValueError("预热未达到最短时间和帧数要求，请重采。")
                segments.append(record)
            finals = []
            for index, item_id in enumerate(capture_ids, start=1):
                staged = attempt_root / "raw" / item_id
                meta_file = staged / "meta.json"
                meta = json.loads(read_json(meta_file))
                extra = meta["extra"]
                extra["warmup_segments"] = segments
                extra["warmup_seconds"] = sum(part["seconds"] for part in segments)
                extra["warmup_discarded_depth_frames"] = sum(part["discarded_depth_frames"] for part in segments)
                if shared:
                    extra.update(warmup_batch_id=capture_id, burst_index=index, burst_count=len(capture_ids))
                meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
                final = raw_root / item_id
                staged.rename(final)
                finals.append(final)
            return tuple(finals)
