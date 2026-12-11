"""FastAPI 服务：网页 Demo 的后端。

启动：python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
"""
import json
import os
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from src import visualize as viz
from src.audio import log_mel_spectrogram, prepare_waveform, read_audio
from src.config import (
    AUDIO_CONFIG, CHECKPOINT_DIR, DATA_ROOT, DEFAULT_CHECKPOINT,
    DEFAULT_KEYWORDS, LABEL_CN, MAX_UPLOAD_BYTES, PROJECT_ROOT, RESULTS_DIR,
)
from src.infer import KeywordSpotter

STATIC_DIR = PROJECT_ROOT / "app" / "static"
SAMPLE_DIR = STATIC_DIR / "samples"
TRAIN_RUNS_DIR = RESULTS_DIR / "live_train"

state = {
    "spotter": None,
    "error": None,
    "train": {
        "proc": None, "log_handle": None, "run_dir": None,
        "log_path": None, "history_path": None, "started": None,
        "arch": "cnn", "epochs": 0, "max_per_class": None,
    },
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        state["spotter"] = KeywordSpotter(DEFAULT_CHECKPOINT)
    except Exception as exc:  # 权重缺失时仍允许打开页面查看提示
        state["error"] = str(exc)
    yield


app = FastAPI(title="语音关键词识别 Demo", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/results", StaticFiles(directory=str(RESULTS_DIR)), name="results")


def get_spotter() -> KeywordSpotter:
    if state["spotter"] is None:
        raise HTTPException(status_code=503, detail=state["error"] or "模型尚未加载")
    return state["spotter"]


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html",
                        headers={"Cache-Control": "no-cache, must-revalidate"})


@app.get("/api/health")
def health():
    return {
        "status": "ok" if state["spotter"] else "model_missing",
        "model_loaded": state["spotter"] is not None,
    }


@app.get("/api/model-info")
def model_info():
    spotter = get_spotter()
    info = spotter.info()
    metrics_path = RESULTS_DIR / f"metrics_{spotter.arch}.json"
    if metrics_path.exists():
        try:
            with open(metrics_path, "r", encoding="utf-8") as f:
                metrics = json.load(f)
            info["test_accuracy"] = metrics.get("test_accuracy")
            info["n_test"] = metrics.get("n_test")
            info["latency_ms"] = metrics.get("batch_latency_ms_per_clip")
        except Exception:
            pass
    return info


@app.get("/api/samples")
def samples():
    if not SAMPLE_DIR.is_dir():
        return {"samples": []}
    files = sorted(p.name for p in SAMPLE_DIR.glob("*.wav"))
    return {"samples": [{"file": name, "label": name.replace(".wav", "")} for name in files]}


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    spotter = get_spotter()
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="音频文件为空")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="音频文件超过 10MB")

    t0 = time.perf_counter()
    try:
        result = spotter.analyze_bytes(data)
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="无法解析音频，请上传 wav / mp3 / m4a 等常见格式",
        )
    result["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    result["filename"] = file.filename
    return result


# =========================================================================
# 数据集可视化 / 特征提取可视化 / 数据增强可视化
# =========================================================================

_PNG_CACHE: dict = {}
_OVERVIEW_CACHE: dict = {}


def _safe_sample_path(label: str, file: str) -> Path:
    """校验并返回数据集音频路径，防止路径穿越。"""
    if label not in DEFAULT_KEYWORDS:
        raise HTTPException(status_code=404, detail="未知关键词类别")
    if (file.startswith(".") or "/" in file or "\\" in file
            or ".." in file or not file.lower().endswith(".wav")):
        raise HTTPException(status_code=400, detail="非法文件名")
    path = (DATA_ROOT / label / file).resolve()
    root = DATA_ROOT.resolve()
    if path != root and root not in path.parents:
        raise HTTPException(status_code=404, detail="音频文件不存在")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="音频文件不存在")
    return path


def _png(key: tuple, generator) -> bytes:
    if key not in _PNG_CACHE:
        _PNG_CACHE[key] = generator()
    return _PNG_CACHE[key]


@app.get("/api/dataset/overview")
def dataset_overview():
    """数据集概览：每类样本数、总数、训练/验证/测试划分。"""
    if "data" not in _OVERVIEW_CACHE:
        classes, total = [], 0
        for kw in DEFAULT_KEYWORDS:
            folder = DATA_ROOT / kw
            count = len(list(folder.glob("*.wav"))) if folder.is_dir() else 0
            classes.append({"name": kw, "cn": LABEL_CN.get(kw, kw), "count": count})
            total += count
        split = {"train": 0, "val": 0, "test": 0}
        try:
            from src.dataset import build_datasets
            train_ds, val_ds, test_ds = build_datasets(
                DATA_ROOT, DEFAULT_KEYWORDS, max_per_class=1500
            )
            split = {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)}
        except Exception:
            pass
        _OVERVIEW_CACHE["data"] = {"total": total, "classes": classes, "split": split}
    return _OVERVIEW_CACHE["data"]


@app.get("/api/dataset/samples/{label}")
def dataset_samples(label: str, limit: int = Query(24, ge=1, le=100)):
    """列出某个关键词类别下的样本文件名（供前端浏览）。"""
    if label not in DEFAULT_KEYWORDS:
        raise HTTPException(status_code=404, detail="未知关键词类别")
    folder = DATA_ROOT / label
    if not folder.is_dir():
        return {"label": label, "cn": LABEL_CN.get(label, label), "samples": []}
    files = sorted(p.name for p in folder.glob("*.wav"))[:limit]
    return {"label": label, "cn": LABEL_CN.get(label, label), "samples": files}


@app.get("/api/dataset/audio/{label}/{file}")
def dataset_audio(label: str, file: str):
    """直接播放数据集中的某条 wav。"""
    return FileResponse(str(_safe_sample_path(label, file)), media_type="audio/wav")


@app.get("/api/visualize/waveform-mel")
def viz_waveform_mel(label: str = Query(...), file: str = Query(...)):
    path = _safe_sample_path(label, file)

    def gen():
        wave, sr = read_audio(path)
        prepared = prepare_waveform(wave, sr, trim=True)
        spec = log_mel_spectrogram(prepared)
        return viz.waveform_mel_png(prepared, spec, sr, f"{label} / {file}")

    return Response(content=_png(("wm", label, file), gen), media_type="image/png")


@app.get("/api/visualize/feature-pipeline")
def viz_feature_pipeline(label: str = Query(...), file: str = Query(...)):
    path = _safe_sample_path(label, file)

    def gen():
        wave, sr = read_audio(path)
        return viz.feature_pipeline_png(wave, sr)

    return Response(content=_png(("fp", label, file), gen), media_type="image/png")


@app.get("/api/visualize/augmentation")
def viz_augmentation(label: str = Query(...), file: str = Query(...)):
    path = _safe_sample_path(label, file)

    def gen():
        wave, sr = read_audio(path)
        return viz.augmentation_png(wave, sr)

    return Response(content=_png(("aug", label, file), gen), media_type="image/png")


def _read_json(path: Path):
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/training/history")
def training_history(arch: str = Query("cnn")):
    data = _read_json(RESULTS_DIR / f"history_{arch}.json")
    if data is None:
        data = _read_json(RESULTS_DIR / "history_cnn.json")
    if data is None:
        raise HTTPException(status_code=404, detail="训练历史不存在")
    return data


# =========================================================================
# 真实训练：在网页上启动本机训练进程，实时读取日志与逐轮指标
# =========================================================================

def _train_device() -> dict:
    import torch
    info = {"torch": torch.__version__, "cuda": torch.cuda.is_available()}
    if info["cuda"]:
        props = torch.cuda.get_device_properties(0)
        info["device"] = torch.cuda.get_device_name(0)
        info["memory_gb"] = round(props.total_memory / 1e9, 1)
    else:
        info["device"] = "CPU"
    return info


def _tail_text(path: Path, n: int = 120) -> str:
    if path is None or not path.exists():
        return ""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return "".join(f.readlines()[-n:])
    except Exception:
        return ""


@app.get("/api/train/device")
def train_device():
    return _train_device()


@app.post("/api/train/start")
def train_start(payload: dict):
    job = state["train"]
    proc = job.get("proc")
    if proc is not None and proc.poll() is None:
        raise HTTPException(status_code=409, detail="已有训练任务在运行，请先停止")

    arch = str(payload.get("arch", "cnn")).lower()
    if arch not in ("cnn", "crnn"):
        raise HTTPException(status_code=400, detail="arch 只能是 cnn 或 crnn")
    epochs = max(1, min(int(payload.get("epochs", 5)), 30))
    batch_size = max(8, min(int(payload.get("batch_size", 96)), 512))
    max_per_class = max(50, min(int(payload.get("max_per_class", 400)), 2000))

    run_dir = TRAIN_RUNS_DIR / f"{arch}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train.log"
    history_path = run_dir / "history.json"
    ckpt_path = run_dir / f"kws_{arch}_live.pt"

    cmd = [
        sys.executable, "-u", "-m", "src.train",
        "--arch", arch,
        "--epochs", str(epochs),
        "--batch-size", str(batch_size),
        "--max-per-class", str(max_per_class),
        "--out", str(ckpt_path),
        "--results-dir", str(run_dir),
        "--live-json", str(history_path),
    ]
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    log_handle = open(log_path, "w", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            cmd, cwd=str(PROJECT_ROOT), stdout=log_handle,
            stderr=subprocess.STDOUT, env=env,
        )
    except Exception as exc:
        log_handle.close()
        raise HTTPException(status_code=500, detail=f"无法启动训练进程：{exc}")

    job.update({
        "proc": proc, "log_handle": log_handle, "run_dir": run_dir,
        "log_path": log_path, "history_path": history_path,
        "started": time.time(), "arch": arch, "epochs": epochs,
        "max_per_class": max_per_class,
    })
    return {
        "ok": True, "run": run_dir.name, "arch": arch, "epochs": epochs,
        "max_per_class": max_per_class, "device": _train_device()["device"],
    }


@app.get("/api/train/status")
def train_status():
    job = state["train"]
    proc = job.get("proc")
    running = proc is not None and proc.poll() is None
    if proc is not None and not running and job.get("log_handle"):
        try:
            job["log_handle"].close()
        except Exception:
            pass
        job["log_handle"] = None

    history = None
    if job.get("history_path"):
        try:
            history = _read_json(job["history_path"])
        except Exception:
            history = None
    return {
        "running": running,
        "returncode": None if proc is None else proc.poll(),
        "elapsed_s": round(time.time() - job["started"], 1) if job.get("started") else 0,
        "arch": job.get("arch"),
        "epochs": job.get("epochs", 0),
        "max_per_class": job.get("max_per_class"),
        "device": _train_device()["device"],
        "log": _tail_text(job.get("log_path"), 120),
        "history": history,
    }


@app.post("/api/train/stop")
def train_stop():
    job = state["train"]
    proc = job.get("proc")
    if proc is None or proc.poll() is not None:
        return {"ok": True, "stopped": False}
    proc.terminate()
    try:
        proc.wait(timeout=8)
    except Exception:
        proc.kill()
    return {"ok": True, "stopped": True}


@app.get("/api/results/metrics")
def results_metrics(arch: str = Query("cnn")):
    data = _read_json(RESULTS_DIR / f"metrics_{arch}.json")
    if data is None:
        data = _read_json(RESULTS_DIR / "metrics.json")
    if data is None:
        raise HTTPException(status_code=404, detail="评估指标不存在")
    return data


@app.get("/api/comparison")
def comparison():
    """汇总 CNN 与 CRNN 的测试指标 + 训练历史，供前端做架构对比。"""
    out = {}
    for arch in ["cnn", "crnn"]:
        metrics = _read_json(RESULTS_DIR / f"metrics_{arch}.json")
        if metrics is None and arch == "cnn":
            metrics = _read_json(RESULTS_DIR / "metrics.json")
        history = _read_json(RESULTS_DIR / f"history_{arch}.json")
        out[arch] = {
            "available": bool(metrics or history),
            "metrics": metrics,
            "history_summary": {
                "best_val_acc": history.get("best_val_acc") if history else None,
                "train_seconds": history.get("train_seconds") if history else None,
                "n_params": history.get("n_params") if history else None,
                "epochs": len(history.get("epoch", [])) if history else 0,
            } if history else None,
        }
    return out


# =========================================================================
# 训练超参数 / 模型结构可视化
# =========================================================================

_AUGMENTATIONS = [
    "随机增益（±6dB）",
    "加性高斯白噪声",
    "随机裁剪 1 秒窗口",
    "SpecAugment 频带/时间遮挡",
]


@app.get("/api/training/hparams")
def training_hparams(arch: str = Query("cnn")):
    """返回某架构的训练超参数、音频配置与增强策略。"""
    history = _read_json(RESULTS_DIR / f"history_{arch}.json") or {}
    hparams = dict(history.get("hparams") or {})

    ckpt_meta = {}
    ckpt_path = CHECKPOINT_DIR / f"kws_{arch}.pt"
    if ckpt_path.exists():
        try:
            import torch
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            ckpt_meta = {
                "max_per_class": ckpt.get("max_per_class"),
                "n_params": ckpt.get("n_params"),
                "best_epoch": ckpt.get("epoch"),
                "n_classes": len(ckpt.get("labels", [])),
            }
        except Exception:
            pass
    for key in ("max_per_class", "n_params"):
        if hparams.get(key) is None and ckpt_meta.get(key) is not None:
            hparams[key] = ckpt_meta[key]

    return {
        "arch": arch,
        "hparams": hparams,
        "checkpoint": ckpt_meta,
        "audio": AUDIO_CONFIG,
        "augmentations": _AUGMENTATIONS,
    }


@app.get("/api/model/architecture")
def model_architecture(arch: str = Query("cnn")):
    """导出模型逐层结构（输出形状、参数量），供前端绘制结构图。"""
    import torch

    from src.model import build_model

    arch = arch.lower()
    if arch not in ("cnn", "crnn"):
        raise HTTPException(status_code=404, detail="未知架构，可选 cnn / crnn")

    n_classes = len(DEFAULT_KEYWORDS)
    model = build_model(arch, n_classes).eval()

    if arch == "cnn":
        entries = [(f"Conv Block {i + 1}", blk) for i, blk in enumerate(model.features)]
        entries += [
            ("全局平均池化", model.pool),
            ("Flatten", model.classifier[0]),
            ("Dropout 0.3", model.classifier[1]),
            ("全连接分类层", model.classifier[2]),
        ]
    else:
        entries = [(f"Conv Block {i + 1}", blk) for i, blk in enumerate(model.features)]
        entries += [
            ("频率池化", model.freq_pool),
            ("双向 GRU (96)", model.gru),
            ("Dropout 0.3", model.classifier[0]),
            ("全连接分类层", model.classifier[1]),
        ]

    records, handles = [], []

    def make_hook(name: str, module):
        def hook(_module, _inputs, output):
            if isinstance(output, tuple):
                output = output[0]
            records.append({
                "name": name,
                "type": type(module).__name__,
                "out_shape": list(output.shape[1:]),
                "params": sum(p.numel() for p in module.parameters()),
            })
        return hook

    handles = [mod.register_forward_hook(make_hook(name, mod)) for name, mod in entries]
    frames = int(AUDIO_CONFIG["sample_rate"] * AUDIO_CONFIG["duration"] / AUDIO_CONFIG["hop_length"]) + 1
    with torch.no_grad():
        model(torch.zeros(1, 1, AUDIO_CONFIG["n_mels"], frames))
    for h in handles:
        h.remove()

    layers = [{
        "name": "输入频谱",
        "type": "Mel Spectrogram",
        "out_shape": [AUDIO_CONFIG["n_mels"], frames],
        "params": 0,
    }] + records
    total_params = sum(p.numel() for p in model.parameters())
    return {
        "arch": arch,
        "input": {"n_mels": AUDIO_CONFIG["n_mels"], "frames": frames,
                  "sample_rate": AUDIO_CONFIG["sample_rate"]},
        "n_classes": n_classes,
        "total_params": total_params,
        "layers": layers,
    }
