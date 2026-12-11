"""项目级配置：路径、关键词列表、音频与频谱参数。"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# 数据目录沿用 mini_speech_commands 名称；当前包含 13 个英文词与 2 个中文词
DATA_ROOT = PROJECT_ROOT / "data" / "mini_speech_commands"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"
STATIC_DIR = PROJECT_ROOT / "app" / "static"

DEFAULT_CHECKPOINT = CHECKPOINT_DIR / "kws_cnn.pt"

# 8 个英文原始词 + 2 个中文词 + 5 个新增英文词（共 15 类）
DEFAULT_KEYWORDS = [
    "yes", "no",
    "up", "down",
    "left", "right",
    "stop", "go",
    "nihao", "zaijian",
    "zero", "one", "two", "cat", "dog",
]

LABEL_CN = {
    "yes": "是",
    "no": "否",
    "up": "向上",
    "down": "向下",
    "left": "向左",
    "right": "向右",
    "stop": "停止",
    "go": "开始",
    "nihao": "你好",
    "zaijian": "再见",
    "zero": "零",
    "one": "一",
    "two": "二",
    "cat": "猫",
    "dog": "狗",
    "on": "打开",
    "off": "关闭",
    "unknown": "未识别",
}

# 音频统一到 16kHz、单声道、1 秒；64 维梅尔频谱
AUDIO_CONFIG = {
    "sample_rate": 16000,
    "duration": 1.0,
    "n_fft": 400,
    "hop_length": 160,
    "n_mels": 64,
    "f_min": 20,
    "f_max": 8000,
}

# 低于该置信度视为“未识别”
CONFIDENCE_THRESHOLD = 0.30

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
