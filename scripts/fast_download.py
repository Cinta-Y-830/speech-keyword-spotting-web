"""多线程分段下载（应对单连接限速）。

用法：
    python scripts/fast_download.py <url> <输出文件> --connections 16
"""
import argparse
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def get_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as response:
        return int(response.headers["Content-Length"])


def download_part(url: str, start: int, end: int, part: Path, retries: int = 5) -> None:
    expected = end - start + 1
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=60) as response, open(part, "wb") as out:
                while True:
                    chunk = response.read(256 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            if part.stat().st_size == expected:
                return
            raise IOError(f"分段大小不符: {part.stat().st_size}/{expected}")
        except Exception as exc:
            if attempt == retries:
                raise
            print(f"[重试 {attempt}] {part.name}: {exc}")
            time.sleep(2 * attempt)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("output")
    parser.add_argument("--connections", type=int, default=16)
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    total = get_size(args.url)
    print(f"[信息] 文件大小 {total / 1024 / 1024:.1f} MB，使用 {args.connections} 个连接")

    if output.exists() and output.stat().st_size == total:
        print("[跳过] 文件已完整下载")
        return

    part_dir = output.with_suffix(output.suffix + ".parts")
    part_dir.mkdir(exist_ok=True)
    size = total // args.connections + 1
    ranges = []
    for index in range(args.connections):
        start = index * size
        end = min(total - 1, start + size - 1)
        if start <= end:
            ranges.append((index, start, end, part_dir / f"part_{index:02d}"))

    start_time = time.time()
    with ThreadPoolExecutor(max_workers=args.connections) as pool:
        futures = [pool.submit(download_part, args.url, s, e, p) for _, s, e, p in ranges]
        while any(not future.done() for future in futures):
            done = sum(p.stat().st_size for _, _, _, p in ranges if p.exists())
            percent = done / total * 100
            speed = done / max(time.time() - start_time, 1e-6)
            sys.stdout.write(
                f"\r  {percent:5.1f}%  {done/1024/1024:.1f}/{total/1024/1024:.1f} MB  "
                f"{speed/1024:.0f} KB/s"
            )
            sys.stdout.flush()
            time.sleep(1.5)
        for future in futures:
            future.result()

    print("\n[合并] 正在拼接分段…")
    with open(output, "wb") as out:
        for _, _, _, part in ranges:
            with open(part, "rb") as src:
                while True:
                    chunk = src.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            part.unlink()
    part_dir.rmdir()
    elapsed = time.time() - start_time
    print(f"[完成] {output}  {output.stat().st_size/1024/1024:.1f} MB，用时 {elapsed:.0f} 秒")


if __name__ == "__main__":
    main()
