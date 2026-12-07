"""Check the dependencies and detect cameras without opening any streams."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for entry in (str(ROOT / "src"), str(ROOT / "scripts")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from calibration_workbench.board_import import import_board  # noqa: E402
from sfa.orbbec import list_devices  # noqa: E402


def main():
    root = Path(__file__).resolve().parents[1]
    print(f"运行环境：Python {sys.version.split()[0]}")
    boards = sorted((root / "棋盘").glob("*.pdf"))
    if not boards:
        print("棋盘目录缺少 PDF。请完整解压发布包。", file=sys.stderr)
        return 1
    for board in boards:
        result = import_board(board.read_bytes())
        print(f"{board.name}：{result['cols']} × {result['rows']} 格，{result['square_mm']:g} mm")
    try:
        devices = list_devices()
    except Exception as exc:
        print(f"相机 SDK 检查失败：{exc}", file=sys.stderr)
        print("Windows N 版请确认已经安装 Media Feature Pack。", file=sys.stderr)
        return 1
    if not devices:
        print("相机 SDK 正常。当前未枚举到相机，接入后可在工作台重新扫描。")
    for device in devices:
        print(f"设备：{device['name']}    序列号：{device['serial']}    接口：{device['connection']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
