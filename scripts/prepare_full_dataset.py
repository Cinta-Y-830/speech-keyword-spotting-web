"""从完整 Speech Commands v2 tar 包中提取需要的词与官方划分文件。

用法:
    py scripts/prepare_full_dataset.py

动作:
1. 删除 zero/one/two/cat/dog 下由 TTS 生成的 spk* 文件（改用真人录音）
2. 从 tar 提取 13 个英文词到 data/mini_speech_commands/<word>/
3. 复制 validation_list.txt / testing_list.txt 到数据根目录
4. 打印各词样本统计
"""
import sys
import tarfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_ROOT  # noqa: E402

TAR_PATH = PROJECT_ROOT / "data" / "_sc_v2" / "speech_commands_v0.02.tar.gz"
EN_WORDS = ["yes", "no", "up", "down", "left", "right", "stop", "go",
            "zero", "one", "two", "cat", "dog",
            "bed", "bird", "follow", "house", "learn",
            "five", "six", "seven", "eight"]
SPLIT_FILES = ["validation_list.txt", "testing_list.txt"]


def main():
    if not TAR_PATH.exists():
        print(f"[错误] 找不到压缩包: {TAR_PATH}")
        sys.exit(1)
    DATA_ROOT.mkdir(parents=True, exist_ok=True)

    # 1. 清除 5 个新词的 TTS 样本
    for kw in ["zero", "one", "two", "cat", "dog"]:
        d = DATA_ROOT / kw
        if d.is_dir():
            removed = 0
            for p in d.glob("spk*_nohash_*.wav"):
                p.unlink()
                removed += 1
            print(f"[清理] {kw}: 删除 TTS 样本 {removed} 条")

    # 2. 提取（只流式读取压缩包一次）
    wanted_dirs = tuple(w + "/" for w in EN_WORDS)
    wanted_files = set(SPLIT_FILES)
    extracted = {w: 0 for w in EN_WORDS}
    print("[解压] 开始提取（需流式读取整个压缩包，请稍候）...")
    with tarfile.open(TAR_PATH, "r:gz") as tf:
        members = []
        split_members = []
        for m in tf:
            name = m.name
            if name.startswith("./"):
                name = name[2:]
            if name in wanted_files:
                split_members.append(m)
                continue
            if not name.endswith(".wav"):
                continue
            parts = name.split("/")
            if len(parts) != 2 or (parts[0] + "/") not in wanted_dirs:
                continue
            members.append(m)
            extracted[parts[0]] += 1
        tf.extractall(path=str(DATA_ROOT), members=members, filter="data")
        # 3. 写入划分文件
        for m in split_members:
            src = tf.extractfile(m)
            with open(DATA_ROOT / m.name, "wb") as f:
                f.write(src.read())
            print(f"[划分] 复制 {m.name}")

    # 4. 统计
    print("\n[统计] 各词样本数：")
    for kw in EN_WORDS + ["nihao", "zaijian"]:
        d = DATA_ROOT / kw
        n = len(list(d.glob("*.wav"))) if d.is_dir() else 0
        print(f"  {kw:<8} {n}")


if __name__ == "__main__":
    main()
