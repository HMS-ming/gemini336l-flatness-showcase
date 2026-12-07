"""Regression checks for checkerboard counts and import scale provenance."""

import io
import json
import sys
import unittest
from pathlib import Path

from PIL import Image, ImageDraw
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, FloatObject, NameObject

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from calibration_workbench.board_import import import_board  # noqa: E402


def image_bytes(crop=None, rotation=0):
    board = Image.new("L", (820, 610), 255)
    draw = ImageDraw.Draw(board)
    for row in range(7):
        for col in range(10):
            if (row + col) % 2 == 0:
                x, y = 70 + col*62, 55 + row*62
                draw.rectangle((x, y, x+61, y+61), fill=0)
    if crop is not None:
        board = board.crop(crop)
    if rotation:
        board = board.rotate(rotation, expand=True)
    stream = io.BytesIO()
    board.save(stream, format="PNG", dpi=(72, 72))
    return stream.getvalue()


def pdf_bytes(unit=1, cell_height=40):
    writer = PdfWriter()
    page = writer.add_blank_page(width=520, height=400)
    page[NameObject("/UserUnit")] = FloatObject(unit)
    commands = ["0 g"]
    for row in range(7):
        for col in range(10):
            if (row + col) % 2 == 0:
                commands.append(f"{50 + col*40} {45 + row*cell_height} 40 {cell_height} re f")
    contents = DecodedStreamObject()
    contents.set_data("\n".join(commands).encode("ascii"))
    page.replace_contents(contents)
    stream = io.BytesIO()
    writer.write(stream)
    return stream.getvalue()


class TestBoardImport(unittest.TestCase):
    def test_image_counts_and_rotation_without_scale(self):
        image = import_board(image_bytes())
        self.assertEqual((image["cols"], image["rows"]), (10, 7))
        self.assertEqual((image["inner_cols"], image["inner_rows"]), (9, 6))
        self.assertIsNone(image["square_mm"])
        rotated = import_board(image_bytes(rotation=90))
        self.assertEqual((rotated["cols"], rotated["rows"]), (7, 10))

    def test_rejects_partial_board_even_if_a_subgrid_is_visible(self):
        for right in (390, 400, 420, 450):
            with self.subTest(right=right), self.assertRaises(ValueError):
                import_board(image_bytes(crop=(0, 0, right, 610)))

    def test_pdf_uses_page_units_and_rejects_inconsistent_scale(self):
        self.assertEqual(import_board(pdf_bytes())["square_mm"], 14.1)
        self.assertEqual(import_board(pdf_bytes(unit=2))["square_mm"], 28.2)
        stretched = import_board(pdf_bytes(cell_height=30))
        self.assertEqual((stretched["cols"], stretched["rows"]), (10, 7))
        self.assertIsNone(stretched["square_mm"])

    def test_reads_explicit_board_in_existing_stereo_result(self):
        payload = {"board": {"cols_squares": 12, "rows_squares": 8, "square_mm": 18.25}}
        result = import_board(json.dumps(payload).encode())
        self.assertEqual((result["cols"], result["rows"], result["square_mm"]), (12, 8, 18.25))
