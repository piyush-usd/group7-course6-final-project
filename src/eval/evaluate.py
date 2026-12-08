"""Evaluation: predictions, metrics, model cost, and results/<model>/metrics.json.

compute_metrics() takes plain arrays, so the SVM baseline and the PyTorch models
are scored the same way. predict() handles both loader modes: uint8 batches
(gpu_aug=True, normalised here exactly as fit() does) and already-normalised
float batches.
"""
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    top_k_accuracy_score,
)

from src.models.factory import build_model
from src.train.trainer import make_gpu_transforms


def get_device():
    """Pick CUDA, then Apple MPS, then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def predict(model, loader, device=None):
    """Return (y_true, y_pred, y_score) with softmax probabilities as y_score."""
    device = device or get_device()
    _, eval_gpu_tf = make_gpu_transforms()
    eval_gpu_tf = eval_gpu_tf.to(device)
    model.to(device).eval()

    ys, scores = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        if x.dtype == torch.uint8:  # same normalisation fit() applies
            x = eval_gpu_tf(x)
        scores.append(torch.softmax(model(x).float(), dim=1).cpu())
        ys.append(y.cpu())

    y_score = torch.cat(scores).numpy()
    return torch.cat(ys).numpy(), y_score.argmax(axis=1), y_score


def compute_metrics(y_true, y_pred, y_score=None, class_names=None, num_classes=None):
    """Score plain arrays. y_score can be probabilities or SVM decision_function output."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if class_names is not None:
        num_classes = len(class_names)
    elif num_classes is None:
        num_classes = np.asarray(y_score).shape[1] if y_score is not None else int(max(y_true.max(), y_pred.max())) + 1
    labels = list(range(num_classes))
    names = list(class_names) if class_names is not None else [str(i) for i in labels]

    m = {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "class_names": names,
        "per_class": classification_report(y_true, y_pred, labels=labels, target_names=names,
                                           output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    if y_score is not None:
        m["top2_accuracy"] = float(top_k_accuracy_score(y_true, y_score, k=2, labels=labels))
    return m


def count_params(model, trainable_only=False):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only))


@torch.no_grad()
def measure_inference_ms(model, device=None, image_size=224, n_runs=200, warmup=20):
    """Mean ms/image at batch size 1, after warm-up passes."""
    device = device or get_device()
    model.to(device).eval()
    x = torch.randn(1, 3, image_size, image_size, device=device)
    for _ in range(warmup):
        model(x)
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(n_runs):
        model(x)
    _sync(device)
    return (time.perf_counter() - t0) * 1000 / n_runs


def training_time_sec(history_paths):
    """Total wall-clock training time from one or more history.csv files (e.g. both ResNet stages)."""
    if isinstance(history_paths, (str, Path)):
        history_paths = [history_paths]
    total = 0.0
    for p in history_paths:
        if Path(p).exists():
            total += float(pd.read_csv(p)["epoch_time_sec"].sum())
    return total


def save_metrics(metrics, model_name, results_dir="results"):
    """Write results/<model_name>/metrics.json and return its path."""
    out = Path(results_dir) / model_name / "metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump({"model": model_name, **metrics}, f, indent=2,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return out


def loader_image_paths(loader):
    """Image paths in loader order, or None if the loader shuffles or has no manifest."""
    ds = loader.dataset
    if not isinstance(loader.sampler, torch.utils.data.SequentialSampler) or not hasattr(ds, "df"):
        return None
    col = getattr(ds, "path_col", "image_path")
    return ds.df[col].astype(str).tolist() if col in ds.df.columns else None


def save_predictions(y_true, y_pred, y_score, model_name, results_dir="results",
                     class_names=None, image_paths=None):
    """Write results/<model_name>/predictions.csv (one row per test image) for error analysis."""
    names = list(class_names) if class_names is not None else None
    df = pd.DataFrame({"y_true": y_true, "y_pred": y_pred})
    if image_paths is not None and len(image_paths) == len(df):
        df.insert(0, "image_path", image_paths)
    if names:
        df["true_label"] = [names[i] for i in df["y_true"]]
        df["pred_label"] = [names[i] for i in df["y_pred"]]
    if y_score is not None:
        df["confidence"] = np.asarray(y_score)[np.arange(len(df)), df["y_pred"].to_numpy()]
    out = Path(results_dir) / model_name / "predictions.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out


def load_checkpoint(name, ckpt_path, num_classes, device=None):
    """Rebuild an architecture with build_model() and load a best.pt state dict."""
    device = device or get_device()
    model = build_model(name, num_classes=num_classes, pretrained=False)
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    return model.to(device).eval()


def evaluate_model(model, loader, model_name, class_names, results_dir="results",
                   history_paths=None, time_inference=True, device=None, split="test"):
    """Predict, score, add cost measures, and save metrics.json. Returns the metrics dict."""
    device = device or get_device()
    y_true, y_pred, y_score = predict(model, loader, device)
    m = compute_metrics(y_true, y_pred, y_score, class_names=class_names)
    m["split"] = split
    m["device"] = str(device)
    m["params"] = count_params(model)
    if time_inference:
        m["inference_ms_per_image"] = measure_inference_ms(model, device)
    if history_paths:
        m["train_time_sec"] = training_time_sec(history_paths)
    save_metrics(m, model_name, results_dir)
    save_predictions(y_true, y_pred, y_score, model_name, results_dir, class_names,
                     loader_image_paths(loader))
    return m


# Final-run checkpoints: model name -> (architecture, stage dirs whose history counts as training time).
# The last stage dir holds the best.pt that gets evaluated.
CHECKPOINTS = {
    "small_cnn": ("small_cnn", ["small_cnn"]),
    "resnet50": ("resnet50", ["resnet50_stage1", "resnet50_stage2"]),
    "efficientnet_b0": ("efficientnet_b0", ["efficientnet_b0_stage1", "efficientnet_b0_stage2"]),
}


def evaluate_checkpoints(test_loader, class_names, results_dir="results", models=None, device=None,
                         out_dir=None):
    """The single test-set run: load each best.pt under results_dir, score it, save metrics.json.

    Outputs go to out_dir (default: results_dir). Missing checkpoints are skipped with a
    message, so this also runs on a partial results folder.
    """
    results_dir = Path(results_dir)
    out_dir = Path(out_dir or results_dir)
    device = device or get_device()
    out = {}
    for name in models or CHECKPOINTS:
        arch, stages = CHECKPOINTS[name]
        ckpt = results_dir / stages[-1] / "best.pt"
        if not ckpt.exists():
            print(f"[skip] {name}: no checkpoint at {ckpt}")
            continue
        model = load_checkpoint(arch, ckpt, len(class_names), device)
        out[name] = evaluate_model(model, test_loader, name, class_names, out_dir,
                                   history_paths=[results_dir / s / "history.csv" for s in stages],
                                   device=device)
        print(f"{name:16s} acc={out[name]['accuracy']:.4f}  macro_f1={out[name]['macro_f1']:.4f}")
    return out


def evaluate_sklearn(model, X_test, y_test, model_name, class_names, results_dir="results", extra=None):
    """Score a fitted sklearn classifier (e.g. the SVM) through compute_metrics()."""
    y_pred = model.predict(X_test)
    y_score = model.decision_function(X_test) if hasattr(model, "decision_function") else None
    m = compute_metrics(y_test, y_pred, y_score, class_names=class_names)
    m["split"] = "test"
    m.update(extra or {})
    save_metrics(m, model_name, results_dir)
    return m
