"""Recognize checkerboard geometry in files imported by the local workbench."""

import io
import json
import math
import threading
from contextlib import closing

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .session import settings

MAX_BOARD_FILE = 12 * 1024 * 1024
MAX_IMAGE_PIXELS = 32 * 1024 * 1024
PDF_LOCK = threading.Lock()
IMAGE_FORMATS = {"PNG", "JPEG", "BMP", "WEBP"}
MM_PER_PDF_POINT = 25.4 / 72


def import_board(payload):
    if payload.lstrip().startswith(b"%PDF-"):
        gray, mm_per_pixel = _pdf_image(payload)
        kind = "pdf"
    elif payload.lstrip(b"\xef\xbb\xbf \t\r\n").startswith(b"{"):
        return _board_json(payload)
    else:
        gray, mm_per_pixel = _image(payload), None
        kind = "image"

    grid = _find_grid(gray)
    rows, cols = grid.shape[:2]
    square_mm = _physical_pitch(grid, mm_per_pixel) if mm_per_pixel is not None else None
    return _result(cols + 1, rows + 1, square_mm, kind)


def _board_json(payload):
    if len(payload) > 512 * 1024:
        raise ValueError("棋盘参数 JSON 不应超过 512 KB。")
    try:
        data = json.loads(payload.decode("utf-8-sig"))
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ValueError("无法读取棋盘参数 JSON。") from exc
    board = data.get("board", data) if isinstance(data, dict) else None
    if not isinstance(board, dict):
        raise ValueError("JSON 中没有棋盘参数。")
    validated = settings({
        "cols": board.get("cols_squares", board.get("cols")),
        "rows": board.get("rows_squares", board.get("rows")),
        "square_mm": board.get("square_mm"),
    })
    return _result(validated["cols"], validated["rows"], validated["square_mm"], "json")


def _result(cols, rows, square_mm, kind):
    return {"cols": cols, "rows": rows, "inner_cols": cols-1, "inner_rows": rows-1,
            "square_mm": square_mm, "kind": kind}


def _image(payload):
    try:
        with Image.open(io.BytesIO(payload)) as source:
            if source.format not in IMAGE_FORMATS:
                raise ValueError("请导入 PNG、JPG、BMP 或 WebP 图片。")
            if source.width*source.height > MAX_IMAGE_PIXELS:
                raise ValueError("图片像素超过 3200 万，请缩小图片后重试。")
            source.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
            oriented = ImageOps.exif_transpose(source)
            if "A" in oriented.getbands() or "transparency" in oriented.info:
                foreground = oriented.convert("RGBA")
                background = Image.new("RGBA", oriented.size, "white")
                oriented = Image.alpha_composite(background, foreground)
            return np.array(oriented.convert("L"))
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ValueError("无法读取文件。请导入 PDF、棋盘图片或棋盘参数 JSON。") from exc


def _pdf_image(payload):
    try:
        import pypdfium2 as pdfium
        from pypdf import PdfReader
    except ImportError as exc:
        raise ValueError("当前 Python 环境缺少 PDF 依赖。请安装项目 requirements.txt。") from exc

    with PDF_LOCK:
        try:
            reader = PdfReader(io.BytesIO(payload))
            if reader.is_encrypted:
                raise ValueError("请使用没有加密的棋盘 PDF。")
            if not reader.pages:
                raise ValueError("PDF 没有可读取的页面。")
            units = float(reader.pages[0].user_unit)
            if not math.isfinite(units) or units <= 0:
                raise ValueError("PDF 首面的物理坐标单位无效。")
            with pdfium.PdfDocument(payload) as document, closing(document[0]) as page:
                width, height = page.get_size()
                if not math.isfinite(width + height) or min(width, height) <= 0:
                    raise ValueError("PDF 首面的页面尺寸无效。")
                scale = 1600 / max(width, height)
                with closing(page.render(scale=scale, grayscale=True)) as bitmap:
                    gray = bitmap.to_numpy().copy()
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("无法渲染 PDF 第一页。请确认文件可正常打开。") from exc
    return gray, units * MM_PER_PDF_POINT / scale


def _find_grid(gray):
    if gray.ndim != 2 or min(gray.shape) < 40 or np.ptp(gray) < 25:
        raise ValueError("没有足够清晰的黑白棋盘。请提供包含整张棋盘的正面图。")
    original_h, original_w = gray.shape
    best = None
    for long_side, seed, extra in (
        (860, (4, 4), 0), (1180, (4, 4), 0), (860, (3, 3), 0),
        (1280, (3, 3), 0), (860, (3, 3), cv2.CALIB_CB_EXHAUSTIVE),
    ):
        ratio = min(1, long_side / max(gray.shape))
        if ratio < 1:
            sample = cv2.resize(gray, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
        else:
            sample = gray
        flags = cv2.CALIB_CB_LARGER | cv2.CALIB_CB_NORMALIZE_IMAGE | extra
        found, corners, meta = cv2.findChessboardCornersSBWithMeta(sample, seed, flags)
        if not found or not (3 <= min(meta.shape) <= max(meta.shape) <= 29):
            continue
        grid = corners.reshape(*meta.shape, 2)
        if not _complete_board(sample, grid):
            continue
        if best is None or grid.size > best.size:
            best = grid * np.array([original_w/sample.shape[1], original_h/sample.shape[0]],
                                   dtype=np.float32)
    if best is None:
        raise ValueError("没有识别出完整棋盘。请用整张棋盘清晰入镜、四周保留白边的图片，或导入原始 PDF。")

    dx = np.median(np.diff(best, axis=1).reshape(-1, 2), axis=0)
    dy = np.median(np.diff(best, axis=0).reshape(-1, 2), axis=0)
    if abs(dx[0])/np.linalg.norm(dx) < abs(dy[0])/np.linalg.norm(dy):
        best = best.transpose(1, 0, 2)
    return best


def _complete_board(gray, grid):
    rows, cols = grid.shape[:2]
    y, x = np.mgrid[:rows, :cols]
    lattice = np.column_stack((x.ravel(), y.ravel())).astype(np.float32)
    H, _ = cv2.findHomography(lattice, grid.reshape(-1, 2))
    if H is None or not np.isfinite(H).all():
        return False
    margin = .26
    bounds = _project(H, [
        [-1-margin, -1-margin], [cols+margin, -1-margin],
        [cols+margin, rows+margin], [-1-margin, rows+margin],
    ])
    height, width = gray.shape
    if (not np.isfinite(bounds).all() or np.any(bounds < 1)
            or np.any(bounds > [width-2, height-2])):
        return False

    pitch = min(np.median(np.linalg.norm(np.diff(grid, axis=0), axis=2)),
                np.median(np.linalg.norm(np.diff(grid, axis=1), axis=2)))
    reproj = np.linalg.norm(_project(H, lattice) - grid.reshape(-1, 2), axis=1)
    if pitch < 5 or np.percentile(reproj, 95) > max(2.5, 0.16*pitch):
        return False

    y, x = np.mgrid[-1:rows, -1:cols]
    centers = np.column_stack((x.ravel()+.5, y.ravel()+.5))
    # Use several samples per cell so dust and minor glare do not define its color.
    shifts = np.array([[0, 0], [.16, 0], [-.16, 0], [0, .16], [0, -.16]])
    coords = _project(H, (centers[:, None, :] + shifts).reshape(-1, 2))
    coords = np.rint(coords).astype(int)
    if (np.any(coords < 0) or np.any(coords > [width-1, height-1])):
        return False
    brightness = np.median(gray[coords[:, 1], coords[:, 0]].reshape(-1, len(shifts)), axis=1)
    parity = ((x.ravel()+y.ravel()) % 2) == 0
    first, second = np.median(brightness[parity]), np.median(brightness[~parity])
    if abs(first-second) < 30:
        return False
    light = parity if first > second else ~parity
    mid = (first+second)/2
    matching = (brightness > mid) == light
    edge = ((x == -1) | (x == cols-1) | (y == -1) | (y == rows-1)).ravel()
    if matching.mean() < .9 or matching[edge].mean() < .83:
        return False

    # An alternating row immediately outside the box indicates a partial grid.
    for x_out, y_out in (
        (np.arange(-1, cols), np.full(cols+1, -2)),
        (np.arange(-1, cols), np.full(cols+1, rows)),
        (np.full(rows+1, -2), np.arange(-1, rows)),
        (np.full(rows+1, cols), np.arange(-1, rows)),
    ):
        exterior = np.column_stack((x_out+.5, y_out+.5))
        expected_light = ((x_out+y_out) % 2 == 0) == (first > second)
        for distance in (.23, .5):
            lattice_points = np.clip(exterior, [-1-distance, -1-distance], [cols+distance, rows+distance])
            pixels = np.rint(_project(H, lattice_points)).astype(int)
            inside = (pixels >= 0).all(axis=1) & (pixels <= [width-1, height-1]).all(axis=1)
            if not inside.all():
                continue
            values = gray[pixels[:, 1], pixels[:, 0]]
            contrast = abs(float(np.median(values[expected_light])) - float(np.median(values[~expected_light])))
            if contrast >= 30 and ((values > mid) == expected_light).mean() >= .85:
                return False
    return True


def _project(H, points):
    points = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(points, H).reshape(-1, 2)


def _physical_pitch(grid, mm_per_pixel):
    horizontal = np.diff(grid, axis=1).reshape(-1, 2).astype(float)
    vertical = np.diff(grid, axis=0).reshape(-1, 2).astype(float)
    all_lengths = np.r_[np.linalg.norm(horizontal, axis=1), np.linalg.norm(vertical, axis=1)]
    estimate = float(np.median(all_lengths))
    if np.percentile(np.abs(all_lengths-estimate), 90) > .025*estimate:
        return None
    dx, dy = np.median(horizontal, axis=0), np.median(vertical, axis=0)
    if abs(float(dx @ dy)) > .025*np.linalg.norm(dx)*np.linalg.norm(dy):
        return None
    length = round(estimate*mm_per_pixel, 1)
    return length if 1 <= length <= 100 else None
