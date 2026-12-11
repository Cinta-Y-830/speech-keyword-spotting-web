"""音频预处理：读取、重采样、静音裁剪、定长、对数梅尔频谱、SpecAugment。

所有训练、评估、推理都复用这里的函数，保证线上线下特征一致。
"""
import io
from functools import lru_cache
from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

from .config import AUDIO_CONFIG


def read_audio(source) -> tuple[torch.Tensor, int]:
    """读取音频，返回 (1, N) 的 float32 张量和采样率。

    source 可以是文件路径、bytes 或二进制文件对象。
    """
    if isinstance(source, (str, Path)):
        data, sr = sf.read(str(source), dtype="float32", always_2d=True)
    else:
        if isinstance(source, bytes):
            source = io.BytesIO(source)
        data, sr = sf.read(source, dtype="float32", always_2d=True)
    wave = torch.from_numpy(data).mean(dim=1)  # 多声道取均值
    return wave.unsqueeze(0), int(sr)


def resample(wave: torch.Tensor, orig_sr: int, target_sr: int) -> torch.Tensor:
    if orig_sr == target_sr:
        return wave
    return torchaudio.functional.resample(wave, orig_sr, target_sr)


def trim_silence(wave: torch.Tensor, frame: int = 160, threshold_db: float = -40.0) -> torch.Tensor:
    """按帧能量裁掉首尾静音，避免录音前后空白占满 1 秒窗口。"""
    n = wave.shape[-1]
    if n < frame * 2:
        return wave
    n_frames = n // frame
    frames = wave[..., : n_frames * frame].reshape(-1, n_frames, frame)
    energy = 10 * torch.log10(frames.pow(2).mean(dim=-1).clamp_min(1e-10))
    mask = (energy > (energy.max() + threshold_db)).squeeze(0)
    idx = torch.nonzero(mask, as_tuple=False).flatten()
    if idx.numel() == 0:
        return wave
    start = int(idx[0].item()) * frame
    end = min(n, (int(idx[-1].item()) + 1) * frame)
    return wave[..., start:end]


def _max_energy_start(wave: torch.Tensor, length: int) -> int:
    """在长音频中找能量最大的 length 采样窗口，保证关键词落在窗口内。"""
    n = wave.shape[-1]
    if n <= length:
        return 0
    energy = wave.pow(2).squeeze(0)
    csum = torch.cumsum(energy, dim=0)
    window = csum[length - 1:] - torch.cat([torch.zeros(1), csum[: n - length]])
    return int(window.argmax().item())


def fix_length(wave: torch.Tensor, length: int, random_crop: bool = False) -> torch.Tensor:
    """把波形裁剪/补零到固定长度，默认以能量最大处为中心。"""
    n = wave.shape[-1]
    if n == length:
        return wave
    if n < length:
        pad = length - n
        return F.pad(wave, (pad // 2, pad - pad // 2))
    if random_crop:
        start = int(torch.randint(0, n - length + 1, (1,)).item())
    else:
        start = _max_energy_start(wave, length)
    return wave[..., start:start + length]


def prepare_waveform(
    wave: torch.Tensor,
    sr: int,
    sample_rate: int = None,
    duration: float = None,
    trim: bool = True,
    random_crop: bool = False,
) -> torch.Tensor:
    """训练/推理统一的波形预处理：单声道 -> 重采样 -> 裁静音 -> 定长。"""
    cfg = AUDIO_CONFIG
    sample_rate = sample_rate or cfg["sample_rate"]
    duration = duration or cfg["duration"]
    if wave.dim() == 1:
        wave = wave.unsqueeze(0)
    wave = resample(wave, sr, sample_rate)
    if trim:
        wave = trim_silence(wave)
    return fix_length(wave, int(sample_rate * duration), random_crop=random_crop)


@lru_cache(maxsize=4)
def _mel_transform(sample_rate: int, n_fft: int, hop_length: int, n_mels: int, f_min: int, f_max: int):
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        f_min=f_min,
        f_max=f_max,
        power=2.0,
        center=True,
    )
    db = torchaudio.transforms.AmplitudeToDB(top_db=80)
    return mel, db


def log_mel_spectrogram(wave: torch.Tensor) -> torch.Tensor:
    """(1, N) 波形 -> (1, n_mels, T) 归一化对数梅尔频谱。

    每条样本独立做 z-score，消除录音音量差异。
    """
    cfg = AUDIO_CONFIG
    mel, db = _mel_transform(
        cfg["sample_rate"], cfg["n_fft"], cfg["hop_length"],
        cfg["n_mels"], cfg["f_min"], cfg["f_max"],
    )
    spec = db(mel(wave))
    spec = (spec - spec.mean()) / (spec.std() + 1e-5)
    return spec


def spec_augment(spec: torch.Tensor, n_freq_masks: int = 2, n_time_masks: int = 2,
                 freq_width: int = 8, time_width: int = 12, generator: torch.Generator = None) -> torch.Tensor:
    """SpecAugment：随机遮挡频带和时间片，提升对噪声、口音的鲁棒性。"""
    spec = spec.clone()
    _, n_mels, n_steps = spec.shape
    for _ in range(n_freq_masks):
        width = int(torch.randint(0, freq_width + 1, (1,), generator=generator).item())
        if width > 0:
            start = int(torch.randint(0, max(1, n_mels - width), (1,), generator=generator).item())
            spec[:, start:start + width, :] = 0.0
    for _ in range(n_time_masks):
        width = int(torch.randint(0, time_width + 1, (1,), generator=generator).item())
        if width > 0:
            start = int(torch.randint(0, max(1, n_steps - width), (1,), generator=generator).item())
            spec[:, :, start:start + width] = 0.0
    return spec
