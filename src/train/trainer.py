"""Shared training loop, discriminative LR helper, tuning, and plots."""
from contextlib import nullcontext
from pathlib import Path
import random
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
import torch
import torch.nn as nn
import torchvision.transforms.v2 as v2

from src.models.factory import build_model, get_head, set_backbone_trainable

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def make_gpu_transforms(aug="standard"):
    """Return (train_gpu_tf, eval_gpu_tf) operating on uint8 GPU batches."""
    jitters = {
        "light": v2.ColorJitter(0.1, 0.1, 0.1, 0.01),
        "standard": v2.ColorJitter(0.2, 0.2, 0.2, 0.02),
    }
    eval_tf = v2.Compose([v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)])
    train_tf = v2.Compose([
        v2.RandomHorizontalFlip(p=0.5),
        jitters[aug],
        eval_tf,
    ])
    return train_tf, eval_tf


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def param_groups(model, cfg):
    """Build AdamW parameter groups with optional backbone_lr / head_lr."""
    lr = float(cfg.get("lr", 1e-3))
    head_lr, backbone_lr = cfg.get("head_lr"), cfg.get("backbone_lr")
    if head_lr is None and backbone_lr is None:
        return [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr}]

    head_ids = {id(p) for p in get_head(model).parameters()}
    backbone = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    head = [p for p in model.parameters() if p.requires_grad and id(p) in head_ids]
    groups = []
    if backbone:
        groups.append({"params": backbone, "lr": float(lr if backbone_lr is None else backbone_lr)})
    if head:
        groups.append({"params": head, "lr": float(lr if head_lr is None else head_lr)})
    return groups


@torch.no_grad()
def run_validation(model, val_dl, loss_fn, device, eval_gpu_tf=None):
    model.eval()
    total_loss, ys, preds = 0.0, [], []
    for x, y in val_dl:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if x.dtype == torch.uint8:
            x = eval_gpu_tf(x)
        logits = model(x)
        total_loss += float(loss_fn(logits, y).item()) * x.size(0)
        preds.append(logits.argmax(dim=1).cpu().numpy())
        ys.append(y.cpu().numpy())

    y_true = np.concatenate(ys)
    y_pred = np.concatenate(preds)
    return {
        "loss": total_loss / max(1, len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def fit(model, train_dl, val_dl, cfg):
    """Train model with AMP, label smoothing, grad clipping, cosine LR, and early stopping."""
    set_seed(int(cfg.get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    out_dir = Path(cfg.get("results_dir", "results")) / cfg.get("name", "model")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "best.pt"

    weights = cfg.get("class_weights")
    if weights is not None:
        weights = torch.as_tensor(weights, dtype=torch.float32, device=device)

    model.to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=float(cfg.get("label_smoothing", 0.1)))
    opt = torch.optim.AdamW(param_groups(model, cfg), weight_decay=float(cfg.get("weight_decay", 1e-4)))
    epochs = int(cfg.get("epochs", 10))
    patience = int(cfg.get("patience", 5))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    train_gpu_tf, eval_gpu_tf = make_gpu_transforms(cfg.get("aug", "standard"))
    train_gpu_tf, eval_gpu_tf = train_gpu_tf.to(device), eval_gpu_tf.to(device)

    best_f1, patience_left, history = -1.0, patience, []
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        train_loss, correct, total = 0.0, 0, 0

        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if x.dtype == torch.uint8:
                x = train_gpu_tf(x)
            opt.zero_grad(set_to_none=True)
            ctx = torch.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
            with ctx:
                logits = model(x)
                loss = loss_fn(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            train_loss += float(loss.item()) * x.size(0)
            correct += int((logits.argmax(dim=1) == y).sum().item())
            total += x.size(0)

        sched.step()
        val = run_validation(model, val_dl, loss_fn, device, eval_gpu_tf=eval_gpu_tf)
        row = {
            "epoch": epoch,
            "train_loss": train_loss / max(1, total),
            "train_accuracy": correct / max(1, total),
            "val_loss": val["loss"],
            "val_accuracy": val["accuracy"],
            "val_macro_f1": val["macro_f1"],
            "epoch_time_sec": round(time.perf_counter() - t0, 2),
        }
        history.append(row)

        mark = ""
        if val["macro_f1"] > best_f1:
            best_f1, patience_left = val["macro_f1"], patience
            torch.save(model.state_dict(), ckpt_path)
            mark = " *"
        else:
            patience_left -= 1

        print(
            f"[{cfg.get('name', 'model')}] {epoch:02d}/{epochs:02d} | "
            f"train_loss={row['train_loss']:.4f} val_loss={row['val_loss']:.4f} "
            f"val_acc={row['val_accuracy']:.4f} val_f1={row['val_macro_f1']:.4f}{mark}"
        )
        if patience_left <= 0:
            break

    df = pd.DataFrame(history)
    df.to_csv(out_dir / "history.csv", index=False)
    if ckpt_path.exists():
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
    return df


def train_resnet50_two_stage(train_dl, val_dl, num_classes, class_weights=None,
                             results_dir="results", run_prefix="resnet50", cfg=None, seed=42):
    """Stage 1: head-only warmup. Stage 2: full fine-tuning with discriminative LRs."""
    cfg = cfg or {}
    s1 = cfg.get("resnet50_stage1", {})
    s2 = cfg.get("resnet50_stage2", {})
    model = build_model("resnet50", num_classes=num_classes, pretrained=True)

    set_backbone_trainable(model, False)
    h1 = fit(model, train_dl, val_dl, {
        "name": f"{run_prefix}_stage1", "results_dir": str(results_dir),
        "epochs": s1.get("epochs", 3), "head_lr": s1.get("head_lr", 1e-3),
        "backbone_lr": 0.0, "label_smoothing": s1.get("label_smoothing", 0.1),
        "patience": s1.get("patience", 3), "class_weights": class_weights, "seed": seed,
    })

    set_backbone_trainable(model, True)
    h2 = fit(model, train_dl, val_dl, {
        "name": f"{run_prefix}_stage2", "results_dir": str(results_dir),
        "epochs": s2.get("epochs", 12), "head_lr": s2.get("head_lr", 3e-4),
        "backbone_lr": s2.get("backbone_lr", 3e-5), "label_smoothing": s2.get("label_smoothing", 0.1),
        "patience": s2.get("patience", 4), "class_weights": class_weights, "seed": seed,
    })
    return model, h1, h2


def run_tuning_grid(model_name, num_classes, train_csv, val_csv, image_root,
                    class_weights=None, lrs=(3e-4, 1e-4, 3e-5),
                    augmentations=("light", "standard"), epochs=5, patience=3,
                    batch_size=64, subset=None, num_workers=2, results_dir="results", seed=42):
    """Search LR x augmentation strength on the validation set and save tuning_log.csv."""
    from torch.utils.data import DataLoader
    from src.data.dataset_transform import GarmentDataset, uint8_tf

    results_dir = Path(results_dir)
    pin = torch.cuda.is_available()
    val_dl = DataLoader(GarmentDataset(val_csv, uint8_tf, subset=subset, root_dir=image_root),
                        batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=pin, persistent_workers=num_workers > 0,
                        prefetch_factor=4 if num_workers > 0 else None)
    train_dl = DataLoader(GarmentDataset(train_csv, uint8_tf, subset=subset, root_dir=image_root),
                          batch_size=batch_size, shuffle=True, num_workers=num_workers,
                          pin_memory=pin, persistent_workers=num_workers > 0,
                          prefetch_factor=4 if num_workers > 0 else None)

    rows = []
    for aug in augmentations:
        for lr in lrs:
            model = build_model(model_name, num_classes=num_classes, pretrained=True)
            hist = fit(model, train_dl, val_dl, {
                "name": f"tune_{model_name}_lr{lr:.0e}_{aug}", "results_dir": str(results_dir),
                "epochs": epochs, "head_lr": lr, "backbone_lr": lr * 0.1, "aug": aug,
                "patience": patience, "class_weights": class_weights, "seed": seed,
            })
            best = hist.loc[hist["val_macro_f1"].idxmax()]
            rows.append({
                "model": model_name, "lr": lr, "augmentation": aug,
                "best_epoch": int(best["epoch"]),
                "best_val_accuracy": float(best["val_accuracy"]),
                "best_val_macro_f1": float(best["val_macro_f1"]),
            })

    df = pd.DataFrame(rows).sort_values("best_val_macro_f1", ascending=False).reset_index(drop=True)
    df.to_csv(results_dir / "tuning_log.csv", index=False)
    return df


def plot_learning_curves(history, out_path=None, title="Learning Curves"):
    df = pd.read_csv(history) if not isinstance(history, pd.DataFrame) else history
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(df["epoch"], df["train_loss"], marker="o", label="Train")
    axes[0].plot(df["epoch"], df["val_loss"], marker="s", label="Val")
    axes[0].set_title(f"{title} — Loss")
    axes[0].set_xlabel("Epoch"); axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(df["epoch"], df["val_accuracy"], marker="o", label="Val Acc")
    axes[1].plot(df["epoch"], df["val_macro_f1"], marker="s", label="Val Macro-F1")
    axes[1].set_title(f"{title} — Validation")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylim(0, 1.05); axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=180, bbox_inches="tight")
    return fig
