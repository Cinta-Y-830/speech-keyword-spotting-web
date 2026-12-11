"""Speech Commands 数据集读取与数据增强。

数据集来自 Google Speech Commands v0.02，目录结构：
    speech_commands_v0.02/
        yes/*.wav
        no/*.wav
        ...
        validation_list.txt
        testing_list.txt
"""
import hashlib
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .audio import (
    log_mel_spectrogram,
    prepare_waveform,
    read_audio,
    spec_augment,
)

AUDIO_EXT = {".wav"}


def read_split_list(root: Path, filename: str) -> set[str]:
    path = root / filename
    if not path.exists():
        return set()
    with open(path, "r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def scan_keywords(root: Path, keywords: list[str]) -> dict[str, list[Path]]:
    result = {}
    for kw in keywords:
        folder = root / kw
        if not folder.is_dir():
            raise FileNotFoundError(f"找不到关键词目录: {folder}")
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in AUDIO_EXT)
        result[kw] = files
    return result


class SpeechCommandsDataset(Dataset):
    """返回 (log_mel, label)。训练时启用随机裁剪、加噪与 SpecAugment。"""

    def __init__(
        self,
        files: list[Path],
        labels: list[int],
        class_names: list[str],
        augment: bool = False,
        seed: int = 42,
    ):
        assert len(files) == len(labels)
        self.files = files
        self.labels = labels
        self.class_names = class_names
        self.augment = augment
        self.seed = seed

    def __len__(self) -> int:
        return len(self.files)

    def _augment_wave(self, wave: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        # 随机增益
        gain = 0.8 + 0.4 * torch.rand(1, generator=generator).item()
        wave = wave * gain
        # 随机加性噪声，模拟环境底噪
        if torch.rand(1, generator=generator).item() < 0.5:
            noise = torch.randn(wave.shape, generator=generator) * 0.01
            wave = wave + noise
        return wave

    def __getitem__(self, index: int):
        path = self.files[index]
        label = self.labels[index]
        wave, sr = read_audio(path)
        wave = prepare_waveform(wave, sr, trim=True, random_crop=self.augment)
        spec = log_mel_spectrogram(wave)
        if self.augment:
            generator = torch.Generator().manual_seed(self.seed + index)
            spec = spec_augment(spec, generator=generator)
        return spec, label


def build_datasets(root, keywords: list[str], max_per_class: int = 700, seed: int = 42):
    """构建训练/验证/测试集。

    训练集：排除官方 validation / testing 列表中的录音，每类最多 max_per_class 条；
    验证集、测试集：严格使用官方划分，保证与课程要求一致。
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(
            f"数据集目录不存在: {root}\n请先运行 python scripts/download_data.py 下载并解压数据集。"
        )

    val_list = read_split_list(root, "validation_list.txt")
    test_list = read_split_list(root, "testing_list.txt")
    split_union = val_list | test_list
    all_files = scan_keywords(root, keywords)
    class_names = list(keywords)
    label_of = {name: i for i, name in enumerate(class_names)}

    train_files, train_labels = [], []
    val_files, val_labels = [], []
    test_files, test_labels = [], []

    generator = torch.Generator().manual_seed(seed)
    for kw in keywords:
        candidates = all_files[kw]
        # 按词判断：该词的录音是否被官方划分覆盖（TTS 生成的中文词不在官方列表中）
        covered = any(p.relative_to(root).as_posix() in split_union for p in candidates)
        if covered:
            train_pool = [p for p in candidates if p.relative_to(root).as_posix() not in split_union]
            val_pool = [p for p in candidates if p.relative_to(root).as_posix() in val_list]
            test_pool = [p for p in candidates if p.relative_to(root).as_posix() in test_list]
        else:
            # mini 子集没有官方划分：按说话人哈希做 8:1:1 划分，避免同一说话人泄漏到测试集
            train_pool, val_pool, test_pool = [], [], []
            for p in candidates:
                speaker = p.stem.split("_")[0]
                bucket = int(hashlib.md5(speaker.encode("utf-8")).hexdigest(), 16) % 10
                if bucket == 0:
                    test_pool.append(p)
                elif bucket == 1:
                    val_pool.append(p)
                else:
                    train_pool.append(p)

        if len(train_pool) > max_per_class:
            idx = torch.randperm(len(train_pool), generator=generator)[:max_per_class].tolist()
            train_pool = [train_pool[i] for i in sorted(idx)]

        train_files += train_pool
        train_labels += [label_of[kw]] * len(train_pool)
        val_files += val_pool
        val_labels += [label_of[kw]] * len(val_pool)
        test_files += test_pool
        test_labels += [label_of[kw]] * len(test_pool)

    train_ds = SpeechCommandsDataset(train_files, train_labels, class_names, augment=True, seed=seed)
    val_ds = SpeechCommandsDataset(val_files, val_labels, class_names, augment=False, seed=seed)
    test_ds = SpeechCommandsDataset(test_files, test_labels, class_names, augment=False, seed=seed)
    return train_ds, val_ds, test_ds
