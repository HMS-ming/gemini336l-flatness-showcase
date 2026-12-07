"""Fail the build if internal project terms leak into the published tree.

Run before committing::

    python scripts/check_sensitive.py
"""

from __future__ import annotations

import sys
from pathlib import Path

FORBIDDEN_TERMS = (
    "大创",
    "子课题",
    "超声",
    "医疗",
    "床旁",
    "探头",
    "CPC8763",
    "abe86d83",
    "ca46b0bd",
    "1a45c7954bed",
    "54f26136",
    "9686037e",
    "3b60751e",
    "48a91374",
)

SCAN_SUFFIXES = {".py", ".js", ".html", ".css", ".md", ".json", ".txt", ".cmd", ".toml", ".yml", ".yaml"}
SKIP_DIRS = {".git", ".venv", "__pycache__", "data", "calib_raw", "outputs", "Log"}


def iter_files(root: Path):
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SCAN_SUFFIXES:
            continue
        if SKIP_DIRS & set(path.relative_to(root).parts):
            continue
        if path.resolve() == Path(__file__).resolve():
            continue
        yield path


def main() -> int:
    # Windows 控制台默认代码页无法编码中文，先统一切到 UTF-8，避免误报失败。
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    root = Path(__file__).resolve().parents[1]
    leaks = []
    for path in iter_files(root):
        text = path.read_text(encoding="utf-8", errors="replace")
        for term in FORBIDDEN_TERMS:
            if term in text:
                leaks.append(f"{path.relative_to(root).as_posix()}: {term}")
    if leaks:
        print("发现未清理的内部字样：")
        for item in leaks:
            print(f"  {item}")
        return 1
    print(f"检查通过：{len(list(iter_files(root)))} 个文件，未发现内部字样。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
