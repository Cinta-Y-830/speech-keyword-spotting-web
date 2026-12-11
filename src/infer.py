"""推理封装：加载权重，输入音频，输出关键词、置信度与频谱图。"""
import base64
import io
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from .audio import log_mel_spectrogram, prepare_waveform, read_audio
from .config import CONFIDENCE_THRESHOLD, DEFAULT_CHECKPOINT, LABEL_CN
from .model import build_model
from .utils import get_device


class KeywordSpotter:
    def __init__(self, checkpoint_path=DEFAULT_CHECKPOINT, device=None,
                 threshold: float = CONFIDENCE_THRESHOLD):
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"未找到模型权重: {self.checkpoint_path}\n请先运行 python -m src.train 训练模型。"
            )
        self.device = device or get_device()
        ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        self.arch = ckpt["arch"]
        self.labels = ckpt["labels"]
        self.label_cn = ckpt.get("label_cn", {k: LABEL_CN.get(k, k) for k in self.labels})
        self.val_acc = ckpt.get("val_acc")
        self.n_params = ckpt.get("n_params")
        self.model = build_model(self.arch, len(self.labels)).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.threshold = threshold

    def info(self) -> dict:
        return {
            "arch": self.arch,
            "labels": self.labels,
            "label_cn": self.label_cn,
            "val_acc": self.val_acc,
            "n_params": self.n_params,
            "threshold": self.threshold,
            "device": str(self.device),
            "checkpoint": self.checkpoint_path.name,
        }

    def _classify(self, spec: torch.Tensor) -> list[dict]:
        with torch.inference_mode():
            logits = self.model(spec.unsqueeze(0).to(self.device))
            probs = torch.softmax(logits, dim=1)[0].cpu()
        k = min(3, len(self.labels))
        values, indices = probs.topk(k)
        return [
            {
                "label": self.labels[i],
                "label_cn": self.label_cn.get(self.labels[i], self.labels[i]),
                "prob": round(float(v), 4),
            }
            for v, i in zip(values.tolist(), indices.tolist())
        ]

    @staticmethod
    def _mel_png(spec: torch.Tensor) -> str:
        fig = plt.figure(figsize=(4.4, 2.1), dpi=150)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.imshow(spec[0].numpy(), aspect="auto", origin="lower", cmap="magma")
        fig.patch.set_alpha(0)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", transparent=True, bbox_inches="tight", pad_inches=0)
        plt.close(fig)
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    def analyze_wave(self, wave: torch.Tensor, sr: int) -> dict:
        wave = prepare_waveform(wave, sr, trim=True)
        spec = log_mel_spectrogram(wave)
        t0 = time.perf_counter()
        topk = self._classify(spec)
        latency = (time.perf_counter() - t0) * 1000

        best = topk[0]
        is_unknown = best["prob"] < self.threshold
        return {
            "label": "unknown" if is_unknown else best["label"],
            "label_cn": LABEL_CN["unknown"] if is_unknown else best["label_cn"],
            "confidence": best["prob"],
            "is_unknown": is_unknown,
            "topk": topk,
            "duration_s": round(wave.shape[-1] / 16000, 2),
            "inference_ms": round(latency, 2),
            "mel_png": self._mel_png(spec),
        }

    def analyze_file(self, path) -> dict:
        wave, sr = read_audio(path)
        return self.analyze_wave(wave, sr)

    def analyze_bytes(self, data: bytes) -> dict:
        wave, sr = read_audio(data)
        return self.analyze_wave(wave, sr)
