"""绘图：训练曲线与混淆矩阵（输出到 results/）。"""
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

plt.rcParams["axes.unicode_minus"] = False
# 优先使用系统中文字体，避免中文显示为方框
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Microsoft JhengHei", "DejaVu Sans"]
ACCENT = "#22d3ee"

# 暗色主题（与网页一致），用于实时生成的可视化图
_DARK = {"bg": "#0b1120", "panel": "#111a2e", "text": "#e8eefc",
         "muted": "#94a3b8", "cyan": "#22d3ee", "violet": "#a78bfa",
         "pink": "#f472b6", "green": "#34d399"}


def plot_training_curves(history: dict, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = history["epoch"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), dpi=160)
    axes[0].plot(epochs, history["train_loss"], label="train", color=ACCENT)
    axes[0].plot(epochs, history["val_loss"], label="val", color="#f472b6")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, history["train_acc"], label="train", color=ACCENT)
    axes[1].plot(epochs, history["val_acc"], label="val", color="#f472b6")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 1.02)
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, labels: list[str], path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(labels)
    fig, ax = plt.subplots(figsize=(7.2, 6.2), dpi=160)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (test set)")
    for i in range(n):
        for j in range(n):
            value = int(cm[i, j])
            if value:
                color = "white" if value > cm.max() * 0.5 else "#0f172a"
                ax.text(j, i, str(value), ha="center", va="center", fontsize=7, color=color)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# =========================================================================
# 实时可视化（供网页调用，返回 PNG 字节；全部复用 src.audio 的特征管线）
# =========================================================================

def _fig_to_bytes(fig, dpi: int = 140) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _style_dark_ax(ax, title: str = ""):
    ax.set_facecolor(_DARK["panel"])
    for spine in ax.spines.values():
        spine.set_color(_DARK["muted"])
    ax.tick_params(colors=_DARK["muted"], labelsize=8)
    ax.xaxis.label.set_color(_DARK["muted"])
    ax.yaxis.label.set_color(_DARK["muted"])
    if title:
        ax.set_title(title, color=_DARK["text"], fontsize=10, pad=6)


def _imshow_spec(ax, spec: torch.Tensor, title: str = ""):
    arr = spec.detach().cpu().numpy()
    if arr.ndim == 3:
        arr = arr[0]
    ax.imshow(arr, aspect="auto", origin="lower", cmap="magma")
    _style_dark_ax(ax, title)
    ax.set_xlabel("时间帧", fontsize=8)
    ax.set_ylabel("梅尔频带", fontsize=8)


def _plot_wave(ax, wave: torch.Tensor, sr: int, title: str = "", color=None):
    arr = wave.detach().cpu().numpy().squeeze()
    t = np.arange(arr.shape[-1]) / float(sr)
    ax.plot(t, arr, color=color or _DARK["cyan"], linewidth=0.7)
    _style_dark_ax(ax, title)
    ax.set_xlabel("时间 (秒)", fontsize=8)
    ax.set_ylabel("幅度", fontsize=8)
    ax.set_ylim(-1.05, 1.05)


def waveform_mel_png(wave: torch.Tensor, spec: torch.Tensor, sr: int = 16000,
                     title: str = "") -> bytes:
    """波形 + 对数梅尔频谱，双子图。"""
    fig = plt.figure(figsize=(7.2, 3.4), facecolor=_DARK["bg"])
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.4], hspace=0.45)
    _plot_wave(fig.add_subplot(gs[0]), wave, sr, "预处理后波形")
    _imshow_spec(fig.add_subplot(gs[1]), spec, "对数梅尔频谱（模型输入）")
    if title:
        fig.suptitle(title, color=_DARK["text"], fontsize=11, y=0.995)
    return _fig_to_bytes(fig)


def feature_pipeline_png(wave: torch.Tensor, sr: int) -> bytes:
    """完整特征提取管线：原始波形 → 重采样/裁静音/定长 → 梅尔频谱 → 对数+归一化 → SpecAugment。

    与训练、推理完全复用 src.audio 中的同一套函数，保证线上线下一致。
    """
    from .audio import (  # 延迟导入，避免循环依赖
        _mel_transform, log_mel_spectrogram, prepare_waveform, spec_augment,
    )
    from .config import AUDIO_CONFIG

    cfg = AUDIO_CONFIG
    prepared = prepare_waveform(wave, sr, trim=True)
    mel_t, db = _mel_transform(
        cfg["sample_rate"], cfg["n_fft"], cfg["hop_length"],
        cfg["n_mels"], cfg["f_min"], cfg["f_max"],
    )
    raw_mel = db(mel_t(prepared))
    norm_mel = (raw_mel - raw_mel.mean()) / (raw_mel.std() + 1e-5)
    gen = torch.Generator().manual_seed(7)
    aug_mel = spec_augment(norm_mel, generator=gen)

    fig = plt.figure(figsize=(11.5, 4.6), facecolor=_DARK["bg"])
    gs = fig.add_gridspec(2, 5, height_ratios=[1, 1.3], hspace=0.55, wspace=0.5)

    _plot_wave(fig.add_subplot(gs[0, 0]), wave, sr, "① 原始波形", _DARK["muted"])
    _plot_wave(fig.add_subplot(gs[0, 1]), prepared, cfg["sample_rate"],
               "② 重采样+裁静音+定长 1s", _DARK["cyan"])
    _imshow_spec(fig.add_subplot(gs[0, 2]), raw_mel, "③ 梅尔频谱 (dB)")
    _imshow_spec(fig.add_subplot(gs[1, 0]), norm_mel, "④ 逐样本 z-score 归一化")
    _imshow_spec(fig.add_subplot(gs[1, 1]), aug_mel, "⑤ SpecAugment 遮挡")

    # 说明区
    ax_note = fig.add_subplot(gs[1, 2:])
    ax_note.axis("off")
    ax_note.set_facecolor(_DARK["panel"])
    notes = (
        "特征提取要点：\n"
        "• 统一到 16 kHz 单声道，裁掉首尾静音，固定 1 秒（16000 采样点）\n"
        "• n_fft=400, hop=160 → 每帧 25ms / 步长 10ms，共 101 帧\n"
        "• 64 个梅尔滤波器组，f_min=20 / f_max=8000 Hz，贴合人耳感知\n"
        "• 转 dB 后做逐样本 z-score，消除录音音量差异\n"
        "• SpecAugment 随机遮挡频带/时间片，增强对噪声与口音的鲁棒性\n"
        "最终输入张量形状：(1, 64, 101)"
    )
    ax_note.text(0.04, 0.5, notes, color=_DARK["text"], fontsize=9.5,
                 va="center", ha="left", linespacing=1.7)
    return _fig_to_bytes(fig)


def augmentation_png(wave: torch.Tensor, sr: int) -> bytes:
    """数据增强前后对比：波形（增益+加噪）与频谱（SpecAugment + 随机裁剪）。"""
    from .audio import log_mel_spectrogram, prepare_waveform, spec_augment
    from .config import AUDIO_CONFIG

    cfg = AUDIO_CONFIG
    prepared = prepare_waveform(wave, sr, trim=True)
    spec = log_mel_spectrogram(prepared)

    # 复现训练集 _augment_wave：随机增益 + 50% 概率加性高斯噪声
    gen = torch.Generator().manual_seed(11)
    gain = 0.8 + 0.4 * torch.rand(1, generator=gen).item()
    wave_aug = prepared * gain
    if torch.rand(1, generator=gen).item() < 0.5:
        wave_aug = wave_aug + torch.randn(wave_aug.shape, generator=gen) * 0.01
    wave_aug = wave_aug.clamp(-1.0, 1.0)
    spec_aug = log_mel_spectrogram(wave_aug)
    spec_aug2 = spec_augment(spec, n_freq_masks=2, n_time_masks=2, generator=gen)

    fig = plt.figure(figsize=(10.5, 4.8), facecolor=_DARK["bg"])
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.3], hspace=0.5, wspace=0.45)

    _plot_wave(fig.add_subplot(gs[0, 0]), prepared, cfg["sample_rate"],
               "原始波形", _DARK["cyan"])
    _plot_wave(fig.add_subplot(gs[0, 1]), wave_aug, cfg["sample_rate"],
               "增强后：增益×{:.2f} + 噪声".format(gain), _DARK["pink"])
    ax_note = fig.add_subplot(gs[0, 2])
    ax_note.axis("off")
    ax_note.set_facecolor(_DARK["panel"])
    ax_note.text(0.05, 0.5,
                 "波形域增强：\n• 随机增益 0.8~1.2\n• 50% 概率加高斯噪声 σ=0.01\n模拟不同录音音量与环境底噪",
                 color=_DARK["text"], fontsize=9, va="center", ha="left", linespacing=1.7)

    _imshow_spec(fig.add_subplot(gs[1, 0]), spec, "原始频谱")
    _imshow_spec(fig.add_subplot(gs[1, 1]), spec_aug2, "SpecAugment 遮挡后")
    ax_note2 = fig.add_subplot(gs[1, 2])
    ax_note2.axis("off")
    ax_note2.set_facecolor(_DARK["panel"])
    ax_note2.text(0.05, 0.5,
                  "频谱域增强：\n• 随机遮挡 2 条频带（宽≤8）\n• 随机遮挡 2 个时间片（宽≤12）\n迫使模型不过度依赖局部时频纹",
                  color=_DARK["text"], fontsize=9, va="center", ha="left", linespacing=1.7)
    return _fig_to_bytes(fig)
