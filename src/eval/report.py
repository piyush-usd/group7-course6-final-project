"""Final comparison: reads results/*/metrics.json and writes the report table and figures.

build_report() produces, under results/report/:
  comparison.csv / comparison.md    model, params, train time, inference ms/img, accuracy, macro-F1, top-2
  metric_bars.png                    accuracy and macro-F1 per model
  per_class_f1_heatmap.png           classes x models
  confusion_matrices.png             one per model, normalised by row
  accuracy_vs_params.png             efficiency trade-off
  confused_pairs.csv                 top confused class pairs per model

The SVM's metrics.json (written by src/features/classical.py) uses different keys
(f1_macro, classification_report, no confusion matrix); normalise_metrics() maps them.
"""
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

from src.eval.error_analysis import confused_pairs_across_models

MODEL_ORDER = ["svm_hog", "small_cnn", "resnet50", "efficientnet_b0", "vit_base_patch16_224"]
DISPLAY_NAMES = {
    "svm_hog": "SVM (HOG + HSV)",
    "small_cnn": "Small CNN",
    "resnet50": "ResNet-50",
    "efficientnet_b0": "EfficientNet-B0",
    "vit_base_patch16_224": "ViT-B/16",
}
KEY_ALIASES = {"f1_macro": "macro_f1", "f1_weighted": "weighted_f1", "test_samples": "n_samples"}

# Chart styling: blue / orange for the two metric series, one blue ramp for heatmaps.
SERIES = ["#257de0", "#f47230"]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ_BLUE = LinearSegmentedColormap.from_list("seq_blue", [
    "#f3f8fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])


def display_name(model):
    return DISPLAY_NAMES.get(model, model)


def normalise_metrics(m, class_names=None):
    """Bring any metrics.json to the evaluate.py schema (macro_f1, per_class keyed by class name)."""
    m = dict(m)
    for old, new in KEY_ALIASES.items():
        if old in m and new not in m:
            m[new] = m.pop(old)
    if "per_class" not in m and "classification_report" in m:
        m["per_class"] = m.pop("classification_report")
    names = m.get("class_names") or class_names
    if names and "per_class" in m:  # sklearn keys classes by index when no target_names were given
        m["per_class"] = {names[int(k)] if k.isdigit() and int(k) < len(names) else k: v
                          for k, v in m["per_class"].items()}
    if names and "class_names" not in m:
        m["class_names"] = list(names)
    return m


def load_all_metrics(results_dir="results", class_names=None, models=None, split="test"):
    """{model_name: metrics} for every results/<model>/metrics.json, in report order."""
    found = {}
    for path in sorted(Path(results_dir).glob("*/metrics.json")):
        name = path.parent.name
        if models is not None and name not in models:
            continue
        m = normalise_metrics(json.loads(path.read_text(encoding="utf-8")), class_names)
        if m.get("split", "test") != split:
            continue
        found[name] = m
    order = {n: i for i, n in enumerate(MODEL_ORDER)}
    return dict(sorted(found.items(), key=lambda kv: (order.get(kv[0], len(order)), kv[0])))


def comparison_table(metrics):
    rows = []
    for name, m in metrics.items():
        rows.append({
            "Model": display_name(name),
            "Params (M)": m["params"] / 1e6 if "params" in m else np.nan,
            "Train time (min)": m["train_time_sec"] / 60 if "train_time_sec" in m else np.nan,
            "Inference (ms/img)": m.get("inference_ms_per_image", np.nan),
            "Accuracy": m.get("accuracy", np.nan),
            "Macro-F1": m.get("macro_f1", np.nan),
            "Top-2 acc": m.get("top2_accuracy", np.nan),
        })
    return pd.DataFrame(rows)


def _style(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def _save(fig, out_path):
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    return fig


def _annotate_cells(ax, values, fmt="{:.2f}", vmax=1.0):
    for (i, j), v in np.ndenumerate(values):
        if np.isnan(v):
            continue
        ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7,
                color="white" if v > 0.55 * vmax else INK)


def plot_metric_bars(metrics, out_path=None):
    names = [display_name(n) for n in metrics]
    x = np.arange(len(names))
    width = 0.38
    fig, ax = plt.subplots(figsize=(max(5, 1.6 * len(names)), 4))
    for k, (key, label) in enumerate([("accuracy", "Accuracy"), ("macro_f1", "Macro-F1")]):
        vals = [m.get(key, np.nan) for m in metrics.values()]
        bars = ax.bar(x + (k - 0.5) * width, vals, width, label=label, color=SERIES[k],
                      edgecolor="white", linewidth=2)
        ax.bar_label(bars, fmt="%.3f", fontsize=8, color=INK, padding=2)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Test score", color=INK_2)
    ax.set_title("Accuracy and macro-F1 by model", color=INK, loc="left")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.0), ncols=2, fontsize=9)
    _style(ax)
    fig.tight_layout()
    return _save(fig, out_path)


def per_class_f1(metrics, class_names):
    data = {display_name(n): [m.get("per_class", {}).get(c, {}).get("f1-score", np.nan) for c in class_names]
            for n, m in metrics.items()}
    return pd.DataFrame(data, index=class_names)


def plot_per_class_f1_heatmap(metrics, class_names, out_path=None):
    df = per_class_f1(metrics, class_names)
    vals = df.to_numpy(dtype=float)
    # start the scale just below the worst score so differences between models stay visible
    vmin = max(0.0, np.floor(np.nanmin(vals) * 10) / 10 - 0.1) if np.isfinite(vals).any() else 0.0
    fig, ax = plt.subplots(figsize=(1.4 * len(df.columns) + 2.5, 0.45 * len(df) + 1.5))
    im = ax.imshow(vals, cmap=SEQ_BLUE, vmin=vmin, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(vals):
        if not np.isnan(v):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if (v - vmin) / (1 - vmin) > 0.55 else INK)
    ax.set_xticks(range(len(df.columns)), df.columns, rotation=20, ha="right")
    ax.set_yticks(range(len(df)), df.index)
    ax.set_title("Per-class F1 (test)", color=INK, loc="left")
    _style(ax, grid_axis=None)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="F1")
    fig.tight_layout()
    return _save(fig, out_path)


def plot_confusion_matrices(metrics, class_names, out_path=None):
    with_cm = {n: m for n, m in metrics.items() if "confusion_matrix" in m}
    if not with_cm:
        return None
    n = len(with_cm)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n + 1.5, 5), squeeze=False)
    for k, (ax, (name, m)) in enumerate(zip(axes[0], with_cm.items())):
        cm = np.asarray(m["confusion_matrix"], dtype=float)
        support = cm.sum(axis=1, keepdims=True)
        cm = np.divide(cm, support, out=np.zeros_like(cm), where=support > 0)
        ax.imshow(cm, cmap=SEQ_BLUE, vmin=0, vmax=1)
        _annotate_cells(ax, np.where(cm >= 0.01, cm, np.nan))
        ax.set_xticks(range(len(class_names)), class_names, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(class_names)), class_names if k == 0 else [], fontsize=8)
        ax.set_xlabel("Predicted", color=INK_2)
        if k == 0:
            ax.set_ylabel("True", color=INK_2)
        ax.set_title(display_name(name), color=INK)
        _style(ax, grid_axis=None)
    fig.suptitle("Confusion matrices (row-normalised)", color=INK, x=0.01, ha="left")
    fig.tight_layout()
    return _save(fig, out_path)


def plot_accuracy_vs_params(metrics, out_path=None):
    pts = [(display_name(n), m["params"], m["accuracy"]) for n, m in metrics.items()
           if "params" in m and "accuracy" in m]
    if not pts:
        return None
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter([p for _, p, _ in pts], [a for _, _, a in pts], s=60, color=SERIES[0],
               edgecolor="white", linewidth=2, zorder=3)
    for name, p, a in pts:
        ax.annotate(name, (p, a), xytext=(6, 4), textcoords="offset points", fontsize=9, color=INK)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([5e5, 1e6, 2e6, 5e6, 1e7, 2e7, 5e7, 1e8]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e6:g}M"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    lo, hi = min(p for _, p, _ in pts), max(p for _, p, _ in pts)
    ax.set_xlim(lo / 1.6, hi * 2.2)
    ax.set_xlabel("Parameters (log scale)", color=INK_2)
    ax.set_ylabel("Test accuracy", color=INK_2)
    ax.set_title("Accuracy vs. model size", color=INK, loc="left")
    _style(ax, grid_axis="both")
    fig.tight_layout()
    return _save(fig, out_path)


def _to_markdown(df):
    try:
        return df.to_markdown(index=False, floatfmt=".3f")
    except ImportError:  # tabulate not installed
        return df.to_string(index=False, float_format=lambda v: f"{v:.3f}")


def build_report(results_dir="results", class_names=None, out_dir=None, models=None):
    """Write every report table and figure. Returns {artifact: path}."""
    results_dir = Path(results_dir)
    out_dir = Path(out_dir or results_dir / "report")
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = load_all_metrics(results_dir, class_names, models)
    if not metrics:
        raise FileNotFoundError(f"No metrics.json files under {results_dir}")
    if class_names is None:
        class_names = next(m["class_names"] for m in metrics.values() if m.get("class_names"))

    paths = {}
    table = comparison_table(metrics)
    table.to_csv(out_dir / "comparison.csv", index=False)
    (out_dir / "comparison.md").write_text(_to_markdown(table) + "\n", encoding="utf-8")
    paths["comparison"] = out_dir / "comparison.csv"

    figures = {
        "metric_bars": lambda p: plot_metric_bars(metrics, p),
        "per_class_f1_heatmap": lambda p: plot_per_class_f1_heatmap(metrics, class_names, p),
        "confusion_matrices": lambda p: plot_confusion_matrices(metrics, class_names, p),
        "accuracy_vs_params": lambda p: plot_accuracy_vs_params(metrics, p),
    }
    for key, draw in figures.items():
        fig = draw(out_dir / f"{key}.png")
        if fig is not None:
            plt.close(fig)
            paths[key] = out_dir / f"{key}.png"

    confused_pairs_across_models(metrics, class_names).to_csv(out_dir / "confused_pairs.csv", index=False)
    paths["confused_pairs"] = out_dir / "confused_pairs.csv"
    return paths
