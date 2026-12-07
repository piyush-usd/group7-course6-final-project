"""Error analysis: most-confused class pairs and a grid of misclassified test images.

Works from results/<model>/metrics.json (confusion matrix) and
results/<model>/predictions.csv (written by evaluate_model()).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


def most_confused_pairs(confusion_matrix, class_names, top_k=10):
    """Rank off-diagonal cells. rate = share of the true class sent to the predicted class."""
    cm = np.asarray(confusion_matrix, dtype=float)
    support = cm.sum(axis=1, keepdims=True)
    rates = np.divide(cm, support, out=np.zeros_like(cm), where=support > 0)
    rows = [{"true": class_names[i], "predicted": class_names[j],
             "count": int(cm[i, j]), "rate": float(rates[i, j])}
            for i in range(len(cm)) for j in range(len(cm)) if i != j and cm[i, j] > 0]
    df = pd.DataFrame(rows, columns=["true", "predicted", "count", "rate"])
    return df.sort_values(["count", "rate"], ascending=False).head(top_k).reset_index(drop=True)


def confused_pairs_across_models(metrics_by_model, class_names, top_k=5):
    """One table with each model's top-k confused pairs (for the report)."""
    frames = []
    for name, m in metrics_by_model.items():
        if "confusion_matrix" in m:
            df = most_confused_pairs(m["confusion_matrix"], class_names, top_k)
            frames.append(df.assign(model=name))
    if not frames:
        return pd.DataFrame(columns=["model", "true", "predicted", "count", "rate"])
    return pd.concat(frames, ignore_index=True)[["model", "true", "predicted", "count", "rate"]]


def misclassified(pred_df, n=16, by="confidence", seed=42):
    """Pick n wrong predictions: the most confident mistakes (default) or a random sample."""
    wrong = pred_df[pred_df["y_true"] != pred_df["y_pred"]]
    if by == "confidence" and "confidence" in wrong.columns:
        return wrong.sort_values("confidence", ascending=False).head(n).reset_index(drop=True)
    return wrong.sample(min(n, len(wrong)), random_state=seed).reset_index(drop=True)


def plot_misclassified_grid(pred_df, class_names, root_dir, out_path=None, n=16, by="confidence",
                            title=None, seed=42):
    """4x4 grid of misclassified images with true label, predicted label and confidence."""
    if "image_path" not in pred_df.columns:
        raise ValueError("predictions.csv has no image_path column; evaluate with an unshuffled loader")
    picks = misclassified(pred_df, n, by, seed)
    cols = 4
    rows = max(1, int(np.ceil(len(picks) / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3.3 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, row in zip(axes.ravel(), picks.itertuples(index=False)):
        path = Path(row.image_path)
        with Image.open(path if path.is_absolute() else Path(root_dir) / path) as im:
            ax.imshow(im.convert("RGB"))
        conf = f" ({row.confidence:.2f})" if hasattr(row, "confidence") else ""
        ax.set_title(f"true: {class_names[row.y_true]}\npred: {class_names[row.y_pred]}{conf}", fontsize=9)
    if title:
        fig.suptitle(title)
    plt.tight_layout()
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig
