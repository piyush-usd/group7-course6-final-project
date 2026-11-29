"""Robust EDA generated from the final split manifests.

Handles quick-test manifests where one or more splits contain zero rows.
An empty class-count table is reported clearly instead of crashing pandas plotting.
"""
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from common import DEFAULT_DATA_DIR, DEFAULT_SPLIT_DIR


def _read_split_csv(path, split_name):
    """Read a split manifest and validate the columns required by EDA."""
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {split_name} manifest: {path}. "
            "Run manifest generation before running EDA."
        )
    df = pd.read_csv(path)
    required = {"class_label", "image_path"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"{path} is missing required columns: {sorted(missing)}. "
            f"Found columns: {list(df.columns)}"
        )
    return df


def run_eda(
    split_dir=DEFAULT_SPLIT_DIR,
    image_root=DEFAULT_DATA_DIR,
    output_dir=None,
    sample_per_class=5,
    seed=42,
):
    split_dir = Path(split_dir)
    image_root = Path(image_root)
    output_dir = Path(output_dir or (image_root / "reports" / "eda"))
    output_dir.mkdir(parents=True, exist_ok=True)

    splits = {
        split: _read_split_csv(split_dir / f"{split}.csv", split)
        for split in ("train", "val", "test")
    }

    # Log manifest sizes early. This is especially useful for small quick tests.
    split_sizes = {name: len(df) for name, df in splits.items()}
    print(f"EDA manifest row counts: {split_sizes}")

    # 1. Class distribution. Do not attempt a plot when all manifests are empty
    # or contain no usable class labels (the original failure case).
    counts_parts = []
    for split_name, df in splits.items():
        if not df.empty:
            part = df[["class_label"]].copy()
            part["split"] = split_name
            part["class_label"] = part["class_label"].fillna("").astype(str).str.strip()
            part = part[part["class_label"] != ""]
            if not part.empty:
                counts_parts.append(part)

    if counts_parts:
        counts = pd.concat(counts_parts, ignore_index=True)
        pivot = pd.crosstab(counts["class_label"], counts["split"])
        # Ensure all expected split columns appear, even when a split has 0 rows.
        pivot = pivot.reindex(columns=["train", "val", "test"], fill_value=0)
        pivot.to_csv(output_dir / "class_counts_by_split.csv")
        ax = pivot.plot(kind="bar", figsize=(13, 5))
        ax.set_title("Class distribution by split")
        ax.set_ylabel("Images")
        ax.set_xlabel("Class")
        plt.tight_layout()
        plt.savefig(output_dir / "class_distribution.png", dpi=180)
        plt.close()
    else:
        warnings.warn(
            "Skipping class_distribution.png: all split manifests are empty or "
            "their class_label values are blank. Check class filtering, local image "
            "validation, and the generated CSV files."
        )
        # Save an explicit empty report so the absence of a chart is documented.
        pd.DataFrame(columns=["class_label", "train", "val", "test"]).to_csv(
            output_dir / "class_counts_by_split.csv", index=False
        )

    # 2. Deterministic sample grid from training images.
    train = splits["train"]
    rng = np.random.default_rng(seed)
    chosen = []
    if not train.empty:
        usable_train = train.dropna(subset=["class_label", "image_path"])
        for _, group in usable_train.groupby("class_label"):
            n = min(sample_per_class, len(group))
            if n:
                indices = rng.choice(group.index.to_numpy(), size=n, replace=False)
                chosen.extend(train.loc[indices].to_dict("records"))

    if chosen:
        cols = min(sample_per_class, max(1, len(chosen)))
        rows = int(np.ceil(len(chosen) / cols))
        fig, axes = plt.subplots(
            rows, cols, figsize=(cols * 2.4, rows * 3.0), squeeze=False
        )
        for ax, row in zip(axes.flat, chosen):
            path = Path(str(row["image_path"]))
            path = path if path.is_absolute() else image_root / path
            try:
                with Image.open(path) as im:
                    ax.imshow(im.convert("RGB"))
                ax.set_title(str(row["class_label"]), fontsize=8)
            except Exception as exc:
                ax.text(0.5, 0.5, f"Could not read image\n{exc}", ha="center", va="center")
            ax.axis("off")
        for ax in axes.flat[len(chosen):]:
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(output_dir / "sample_grid.png", dpi=180)
        plt.close()
    else:
        warnings.warn("Skipping sample_grid.png: no training records are available.")

    # 3. Image dimensions and aspect ratio. Empty manifests are valid in quick
    # tests; unreadable paths are skipped and reported by the validation stage.
    dimensions = []
    for split_name, df in splits.items():
        if df.empty:
            continue
        usable = df.dropna(subset=["image_path"])
        sample = usable.sample(
            n=min(3000, len(usable)), random_state=seed
        ) if len(usable) else usable
        for row in sample.to_dict("records"):
            path = Path(str(row["image_path"]))
            path = path if path.is_absolute() else image_root / path
            try:
                with Image.open(path) as im:
                    width, height = im.size
                    if height <= 0:
                        continue
                    rgb = np.asarray(im.convert("RGB"))
                    dimensions.append({
                        "split": split_name,
                        "width": width,
                        "height": height,
                        "aspect_ratio": width / height,
                        "border_mean_brightness": float(rgb[0, :, :].mean()),
                    })
            except Exception:
                continue

    if dimensions:
        dim_df = pd.DataFrame(dimensions)
        dim_df.to_csv(output_dir / "image_dimensions_sample.csv", index=False)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(dim_df["aspect_ratio"], bins=40)
        ax.set_title("Image aspect ratio (sampled)")
        ax.set_xlabel("Width / height")
        plt.tight_layout()
        plt.savefig(output_dir / "aspect_ratio.png", dpi=180)
        plt.close()
    else:
        warnings.warn("Skipping image dimension plots: no readable images were found.")

    print(f"EDA outputs saved to {output_dir}")
    return {
        "split_sizes": split_sizes,
        "class_count_rows": sum(len(df) for df in counts_parts),
        "dimension_samples": len(dimensions),
        "output_dir": str(output_dir),
    }
