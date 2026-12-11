"""两种模型：轻量 CNN 基线 与 CRNN（CNN + BiGRU）。"""
import torch
import torch.nn as nn


def conv_block(in_ch: int, out_ch: int, pool: bool = True) -> nn.Sequential:
    layers = [
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    ]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class KeywordCNN(nn.Module):
    """4 层卷积 + 全局平均池化，参数量小，CPU 上也能快速训练与推理。"""

    def __init__(self, num_classes: int = 10, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 128),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


class KeywordCRNN(nn.Module):
    """卷积提取局部时频特征，BiGRU 建模时间上下文。"""

    def __init__(self, num_classes: int = 10, hidden_size: int = 96, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 32),
            conv_block(32, 64),
            conv_block(64, 128),
        )
        self.freq_pool = nn.AdaptiveAvgPool2d((1, None))
        self.gru = nn.GRU(
            input_size=128,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)              # (B, 128, F, T)
        x = self.freq_pool(x)             # (B, 128, 1, T)
        x = x.squeeze(2).transpose(1, 2)  # (B, T, 128)
        x, _ = self.gru(x)                # (B, T, 2H)
        x = x.mean(dim=1)                 # 时间维平均池化
        return self.classifier(x)


def build_model(arch: str, num_classes: int) -> nn.Module:
    arch = arch.lower()
    if arch == "cnn":
        return KeywordCNN(num_classes)
    if arch == "crnn":
        return KeywordCRNN(num_classes)
    raise ValueError(f"未知模型结构: {arch}，可选 cnn / crnn")
