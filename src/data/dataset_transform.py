"""Shared transforms, contour crop, class weights, Dataset and DataLoader."""
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader
try:
    from .common import DEFAULT_DATA_DIR, DEFAULT_SPLIT_DIR
except ImportError:
    from common import DEFAULT_DATA_DIR, DEFAULT_SPLIT_DIR
import matplotlib.pyplot as plt

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class LetterboxResize:
    def __init__(self, size=224, fill=(255, 255, 255)):
        self.size, self.fill = int(size), fill
    def __call__(self, img):
        img = img.convert("RGB")
        contained = ImageOps.contain(img, (self.size, self.size), method=Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (self.size, self.size), self.fill)
        canvas.paste(contained, ((self.size - contained.width)//2, (self.size - contained.height)//2))
        return canvas


# No random crop: preserve full garment edges and hems.
train_tf = T.Compose([
    LetterboxResize(224), T.RandomHorizontalFlip(p=0.5),
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
    T.ToTensor(), T.Normalize(MEAN, STD),
])
eval_tf = T.Compose([LetterboxResize(224), T.ToTensor(), T.Normalize(MEAN, STD)])
uint8_tf = T.Compose([LetterboxResize(224), T.PILToTensor()])


def get_class_weights(train_csv=None, num_classes=None):
    train_csv = Path(train_csv or (DEFAULT_SPLIT_DIR / "train.csv"))
    df = pd.read_csv(train_csv)
    if df.empty:
        raise ValueError("Training manifest is empty; cannot calculate class weights")
    labels = df["label_idx"].astype(int)
    inferred_k = int(labels.max()) + 1
    if num_classes is None:
        # Prefer the canonical class count so a class removed entirely by
        # deduplication is detected instead of silently omitted.
        candidates = [train_csv.parent.parent / "metadata" / "classes.json",
                      train_csv.parent.parent / "classes.json",
                      DEFAULT_DATA_DIR / "classes.json"]
        for classes_path in candidates:
            if classes_path.exists():
                import json
                with classes_path.open("r", encoding="utf-8") as f:
                    num_classes = json.load(f).get("total_classes")
                if num_classes:
                    break
    k = int(num_classes or inferred_k)
    counts = labels.value_counts().reindex(range(k), fill_value=0).sort_index()
    missing = counts[counts == 0].index.tolist()
    if missing:
        raise ValueError(f"No training samples for class indices {missing}; cannot compute weights")
    n, weights = len(df), n_classes_weights(len(df), k, counts.to_numpy(dtype=np.float64))
    return torch.tensor(weights, dtype=torch.float32)


def n_classes_weights(n, k, counts):
    return n / (k * counts)


def contour_crop(img_rgb, margin=0.05, min_area_frac=0.2):
    arr = np.asarray(img_rgb.convert("RGB") if isinstance(img_rgb, Image.Image) else img_rgb)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.dilate(cv2.Canny(gray, 50, 150), None, iterations=2)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return arr
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    H, W = arr.shape[:2]
    if w * h < min_area_frac * H * W:
        return arr
    dx, dy = int(margin * W), int(margin * H)
    return arr[max(0, y-dy):min(H, y+h+dy), max(0, x-dx):min(W, x+w+dx)]


def contour_crop_pil(img, **kwargs):
    return Image.fromarray(contour_crop(img, **kwargs))


def generate_contour_comparison(csv_path=None, out_path=None, n_samples=5, root_dir=DEFAULT_DATA_DIR, seed=42):
    """Save a reproducible before/after contour-crop comparison figure."""
    csv_path = Path(csv_path or (DEFAULT_SPLIT_DIR / "train.csv"))
    out_path = Path(out_path or (DEFAULT_DATA_DIR / "reports" / "eda" / "contour_crop_before_after.png"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"Cannot create contour comparison from empty manifest: {csv_path}")
    sample = df.sample(n=min(n_samples, len(df)), random_state=seed).reset_index(drop=True)
    fig, axes = plt.subplots(2, len(sample), figsize=(max(4, len(sample) * 3), 6), squeeze=False)
    path_col = "image_path" if "image_path" in sample.columns else "path"
    for col, row in enumerate(sample.to_dict("records")):
        path = Path(str(row[path_col])); path = path if path.is_absolute() else Path(root_dir) / path
        with Image.open(path) as im: original = im.convert("RGB")
        cropped = contour_crop_pil(original)
        axes[0, col].imshow(original); axes[0, col].set_title(f"Original\n{row.get('class_label', row.get('label', ''))}", fontsize=8)
        axes[1, col].imshow(cropped); axes[1, col].set_title("Contour crop", fontsize=8)
        axes[0, col].axis("off"); axes[1, col].axis("off")
    plt.tight_layout(); plt.savefig(out_path, dpi=180, bbox_inches="tight"); plt.close(fig)
    print(f"Saved contour comparison: {out_path}")
    return out_path


class GarmentDataset(Dataset):
    def __init__(self, csv_path, transform=None, subset=None, crop_fn=None, root_dir=DEFAULT_DATA_DIR):
        self.df = pd.read_csv(csv_path)
        if subset is not None:
            if not isinstance(subset, int) or subset < 1:
                raise ValueError("subset must be None or a positive integer (images per class)")
            self.df = (self.df.groupby("label_idx", group_keys=False, sort=True)
                       .head(subset).reset_index(drop=True))
        self.transform = transform or eval_tf
        self.crop_fn = crop_fn
        self.root_dir = Path(root_dir)
        self.path_col = "image_path" if "image_path" in self.df.columns else "path"
        if "label_idx" not in self.df.columns:
            raise ValueError("Manifest must contain label_idx")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        path = Path(str(row[self.path_col]))
        if not path.is_absolute():
            path = self.root_dir / path
        with Image.open(path) as im:
            image = im.convert("RGB")
        if self.crop_fn is not None:
            image = self.crop_fn(image)
        image = self.transform(image)
        return image, torch.tensor(int(row["label_idx"]), dtype=torch.long)


def get_dataloader(split, batch_size=64, train=False, subset=None, crop=False,
                   num_workers=2, split_dir=DEFAULT_SPLIT_DIR, root_dir=DEFAULT_DATA_DIR,
                   pin_memory=None, drop_last=False, gpu_aug=False):
    if split not in {"train", "val", "test"}:
        raise ValueError("split must be one of: train, val, test")
    csv_path = Path(split_dir) / f"{split}.csv"
    tf = uint8_tf if gpu_aug else (train_tf if train else eval_tf)
    dataset = GarmentDataset(csv_path, tf, subset,
                              contour_crop_pil if crop else None, root_dir)
    return DataLoader(dataset, batch_size=batch_size, shuffle=bool(train and split == "train"),
                      num_workers=num_workers,
                      pin_memory=torch.cuda.is_available() if pin_memory is None else pin_memory,
                      persistent_workers=num_workers > 0,
                      prefetch_factor=4 if num_workers > 0 else None,
                      drop_last=drop_last)
