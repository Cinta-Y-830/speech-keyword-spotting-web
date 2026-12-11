"""健壮的分段并发下载器：支持断点续传与自动重试。

用法:
    py scripts/download_sc.py
已有 part_* 分片会被续传，不会重新下载已完成部分。
"""
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from math import ceil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "data" / "_sc_v2"
FINAL = OUT_DIR / "speech_commands_v0.02.tar.gz"
URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
N = 32
TIMEOUT = 60


def head_size() -> int:
    req = urllib.request.Request(URL, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as r:
        return int(r.headers["Content-Length"])


def part_path(i: int) -> Path:
    return OUT_DIR / f"part_{i:02d}"


def download_part(i: int, total: int) -> str:
    chunk = ceil(total / N)
    start = i * chunk
    end = min((i + 1) * chunk - 1, total - 1)
    expected = end - start + 1
    path = part_path(i)
    fails = 0
    while True:
        have = path.stat().st_size if path.exists() else 0
        if have == expected:
            return f"part {i:02d} OK ({have} bytes)"
        if have > expected:
            with open(path, "r+b") as f:
                f.truncate(expected)
            return f"part {i:02d} OK (truncated to {expected})"
        req = urllib.request.Request(URL, headers={"Range": f"bytes={start + have}-{end}"})
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                if r.status != 206:
                    raise RuntimeError(f"expected 206, got {r.status}")
                with open(path, "ab") as f:
                    while True:
                        buf = r.read(1 << 16)
                        if not buf:
                            break
                        f.write(buf)
            fails = 0
        except Exception as exc:
            fails += 1
            if fails > 60:
                return f"part {i:02d} FAILED after {fails} tries: {exc}"
            time.sleep(min(3 + fails, 20))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    total = head_size()
    print(f"[下载] 总大小 {total} ({total/1024/1024:.1f} MB), {N} 分片, 每片约 {ceil(total/N)/1024/1024:.1f} MB")
    with ThreadPoolExecutor(max_workers=N) as pool:
        futures = [pool.submit(download_part, i, total) for i in range(N)]
        done = 0
        for fut in as_completed(futures):
            done += 1
            print(f"  [{done}/{N}] {fut.result()}")

    # 合并
    print("[合并] 写入最终文件...")
    if FINAL.exists():
        FINAL.unlink()
    with open(FINAL, "wb") as out:
        for i in range(N):
            with open(part_path(i), "rb") as f:
                while True:
                    buf = f.read(1 << 20)
                    if not buf:
                        break
                    out.write(buf)
    got = FINAL.stat().st_size
    print(f"[合并] 完成 got={got} expected={total}")
    if got == total:
        print("SIZE_OK")
        for i in range(N):
            part_path(i).unlink(missing_ok=True)
    else:
        print("SIZE_MISMATCH")
        sys.exit(1)


if __name__ == "__main__":
    main()
