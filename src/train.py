"""训练脚本：python -m src.train --arch cnn --epochs 12"""
import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import (
    AUDIO_CONFIG,
    CHECKPOINT_DIR,
    DATA_ROOT,
    DEFAULT_KEYWORDS,
    LABEL_CN,
    RESULTS_DIR,
)
from .dataset import build_datasets
from .model import build_model
from .utils import get_device, save_json, set_seed
from .visualize import plot_training_curves


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for specs, labels in loader:
            specs, labels = specs.to(device), labels.to(device)
            logits = model(specs)
            loss = criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


def main():
    parser = argparse.ArgumentParser(description="训练语音关键词识别模型")
    parser.add_argument("--data-root", default=str(DATA_ROOT))
    parser.add_argument("--keywords", default=",".join(DEFAULT_KEYWORDS))
    parser.add_argument("--max-per-class", type=int, default=700)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--arch", choices=["cnn", "crnn"], default="cnn")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=None)
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--live-json", default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    if device.type == "cuda":
        print(f"[设备] GPU {torch.cuda.get_device_name(0)}，CUDA {torch.version.cuda}")
    keywords = [k.strip() for k in args.keywords.split(",") if k.strip()]

    print(f"[数据] 读取 {args.data_root}")
    train_ds, val_ds, _ = build_datasets(
        args.data_root, keywords, max_per_class=args.max_per_class, seed=args.seed
    )
    print(f"[数据] 训练 {len(train_ds)} 条 / 验证 {len(val_ds)} 条 / 类别 {len(keywords)} 个")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=0, drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    model = build_model(args.arch, len(keywords)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[模型] {args.arch.upper()} 参数量 {n_params/1e6:.2f}M，设备 {device}")

    # 按类别样本数反比设置权重，缓解中文词样本少导致的不均衡
    from collections import Counter
    counts = Counter(train_ds.labels)
    total = len(train_ds.labels)
    class_weights = torch.tensor(
        [total / (len(keywords) * max(counts.get(i, 0), 1)) for i in range(len(keywords))],
        dtype=torch.float32, device=device,
    )
    print(f"[权重] 类别权重 {class_weights.min():.2f}~{class_weights.max():.2f}")
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    out_path = Path(args.out) if args.out else CHECKPOINT_DIR / f"kws_{args.arch}.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    hparams = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "optimizer": "AdamW",
        "weight_decay": 1e-4,
        "scheduler": "CosineAnnealingLR",
        "label_smoothing": 0.05,
        "grad_clip": 5.0,
        "seed": args.seed,
        "max_per_class": args.max_per_class,
        "dropout": 0.3,
        "class_weight": "按类别样本数反比",
    }

    history = {"epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [],
               "lr": [], "grad_norm": [], "layer_stats": {}, "hparams": hparams}
    best_acc = 0.0
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        epoch_grad_norms = []
        epoch_lr = optimizer.param_groups[0]["lr"]
        for step, (specs, labels) in enumerate(train_loader, start=1):
            specs, labels = specs.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(specs)
            loss = criterion(logits, labels)
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            epoch_grad_norms.append(float(grad_norm))
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
            if step % 20 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} "
                      f"loss={loss.item():.4f} acc={correct/total:.3f}")

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        history["epoch"].append(epoch)
        history["train_loss"].append(round(train_loss, 4))
        history["train_acc"].append(round(train_acc, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(round(val_acc, 4))
        history["lr"].append(round(epoch_lr, 8))
        history["grad_norm"].append(round(sum(epoch_grad_norms) / max(len(epoch_grad_norms), 1), 4))
        for name, param in model.named_parameters():
            if param.dim() < 2:
                continue
            stats = history["layer_stats"].setdefault(name, {"mean": [], "std": []})
            stats["mean"].append(round(float(param.detach().mean()), 6))
            stats["std"].append(round(float(param.detach().std()), 6))

        print(f"[Epoch {epoch:02d}] train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
              f"lr={epoch_lr:.6f} grad_norm={history['grad_norm'][-1]:.3f}")

        if args.live_json:
            save_json(history, args.live_json)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "arch": args.arch,
                    "labels": keywords,
                    "label_cn": {k: LABEL_CN.get(k, k) for k in keywords},
                    "audio_config": AUDIO_CONFIG,
                    "state_dict": model.state_dict(),
                    "val_acc": best_acc,
                    "epoch": epoch,
                    "max_per_class": args.max_per_class,
                    "n_params": n_params,
                    "hparams": hparams,
                },
                out_path,
            )
            print(f"  -> 保存最佳权重 {out_path} (val_acc={best_acc:.4f})")

    elapsed = time.time() - start
    history["best_val_acc"] = round(best_acc, 4)
    history["train_seconds"] = round(elapsed, 1)
    history["n_params"] = n_params
    save_json(history, results_dir / f"history_{args.arch}.json")
    plot_training_curves(history, results_dir / f"training_curve_{args.arch}.png")
    print(f"[完成] 用时 {elapsed/60:.1f} 分钟，最佳验证准确率 {best_acc:.4f}")
    print(f"[完成] 权重: {out_path}")


if __name__ == "__main__":
    main()
