"""下载并解压 mini Speech Commands（8 个关键词，约 173MB）。

数据集说明：https://www.tensorflow.org/datasets/catalog/speech_commands
使用官方 mini 子集，每类约 1000 条 1 秒音频，CPU 也能在几分钟内训练完成。

用法：
    python scripts/download_data.py
"""
import subprocess
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ARCHIVE = DATA_DIR / "mini_speech_commands.zip"
TARGET = DATA_DIR / "mini_speech_commands"
URL = "https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if TARGET.is_dir() and any(TARGET.glob("*/*.wav")):
        print(f"[跳过] 数据集已存在: {TARGET}")
        return

    if not (ARCHIVE.exists() and zipfile.is_zipfile(ARCHIVE)):
        print("[下载] 使用 16 线程分段下载…")
        downloader = Path(__file__).with_name("fast_download.py")
        subprocess.check_call([
            sys.executable, str(downloader), URL, str(ARCHIVE), "--connections", "16",
        ])

    print(f"[解压] {ARCHIVE} -> {DATA_DIR}")
    with zipfile.ZipFile(ARCHIVE) as zf:
        zf.extractall(DATA_DIR)

    if ARCHIVE.exists():
        ARCHIVE.unlink()
        print("[清理] 已删除压缩包")

    print(f"[完成] 数据集位置: {TARGET}")
    print("下一步: python scripts/export_samples.py")


if __name__ == "__main__":
    main()
