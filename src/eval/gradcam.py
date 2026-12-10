"""Grad-CAM heatmaps for the CNN models (pytorch_grad_cam, `pip install grad-cam`).

Main entry point is gradcam_grid(): rows are test images (some correct, some wrong),
columns are the original image and one heatmap per model, titled with that model's
prediction. It shows whether a model looks at the garment or at the background / face.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.data.dataset_transform import MEAN, STD, LetterboxResize
from src.eval.report import display_name


def _efficientnet_layer(m):
    # timm names it conv_head; torchvision's fallback ends in features[-1]
    return [m.conv_head] if hasattr(m, "conv_head") else [m.features[-1]]


TARGET_LAYERS = {
    "small_cnn": lambda m: [m.features[-1]],
    "resnet50": lambda m: [m.layer4[-1]],
    "efficientnet_b0": _efficientnet_layer,
}


def load_image(path, size=224):
    """Return (rgb float array in [0, 1] for display, normalised 1x3xHxW tensor for the model)."""
    with Image.open(path) as im:
        img = LetterboxResize(size)(im)
    rgb = np.asarray(img, dtype=np.float32) / 255.0
    x = (torch.from_numpy(rgb).permute(2, 0, 1) - torch.tensor(MEAN).view(3, 1, 1)) / torch.tensor(STD).view(3, 1, 1)
    return rgb, x.unsqueeze(0)


def gradcam(model, model_name, x, device=None):
    """Heatmaps (N x H x W in [0, 1]) for the predicted class, plus softmax probabilities."""
    from pytorch_grad_cam import GradCAM

    device = device or next(model.parameters()).device
    model.eval()
    x = x.to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x).float(), dim=1).cpu().numpy()
    with GradCAM(model=model, target_layers=TARGET_LAYERS[model_name](model)) as cam:
        heatmaps = cam(input_tensor=x, targets=None)  # None -> explain the predicted class
    return heatmaps, probs


def overlay(rgb, heatmap):
    from pytorch_grad_cam.utils.image import show_cam_on_image
    return show_cam_on_image(rgb, heatmap, use_rgb=True)


def pick_examples(pred_df, n_correct=4, n_wrong=4, seed=42):
    """Sample correct and wrong rows from a predictions.csv DataFrame (needs image_path)."""
    if "image_path" not in pred_df.columns:
        raise ValueError("predictions.csv has no image_path column; evaluate with an unshuffled loader")
    ok = pred_df[pred_df["y_true"] == pred_df["y_pred"]]
    bad = pred_df[pred_df["y_true"] != pred_df["y_pred"]]
    rows = [ok.sample(min(n_correct, len(ok)), random_state=seed),
            bad.sample(min(n_wrong, len(bad)), random_state=seed)]
    return pd.concat(rows).reset_index(drop=True)


def gradcam_grid(models, examples, class_names, root_dir, out_path=None, device=None, size=224):
    """Plot the Grad-CAM grid.

    models: dict model_name -> loaded model (keys must be in TARGET_LAYERS).
    examples: DataFrame with image_path and y_true (e.g. from pick_examples()).
    """
    root_dir = Path(root_dir)
    n_rows, n_cols = len(examples), len(models) + 1
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.4 * n_cols, 2.5 * n_rows), squeeze=False)

    for r, row in enumerate(examples.itertuples(index=False)):
        path = Path(row.image_path)
        rgb, x = load_image(path if path.is_absolute() else root_dir / path, size)
        axes[r, 0].imshow(rgb)
        axes[r, 0].set_title(f"true: {class_names[row.y_true]}", fontsize=8)
        for c, (name, model) in enumerate(models.items(), start=1):
            heat, probs = gradcam(model, name, x, device)
            pred = int(probs[0].argmax())
            axes[r, c].imshow(overlay(rgb, heat[0]))
            axes[r, c].set_title(f"{display_name(name)}\n{class_names[pred]} ({probs[0, pred]:.2f})", fontsize=8,
                                 color="tab:green" if pred == row.y_true else "tab:red")
    for ax in axes.ravel():
        ax.axis("off")
    plt.tight_layout()
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig
