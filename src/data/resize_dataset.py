"""One-time, resumable image resize for train/val/test. No downloads."""
from pathlib import Path
import hashlib
import pandas as pd
from PIL import Image, UnidentifiedImageError
from common import DEFAULT_DATA_DIR, DEFAULT_SPLIT_DIR, resolve_image_path


def resize_longer_side(img, max_side=256):
    if max_side < 1:
        raise ValueError("max_side must be positive")
    w, h = img.size
    scale = min(max_side / max(w, h), 1.0)  # never upscale small source images
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return img.resize(size, Image.Resampling.LANCZOS) if size != img.size else img.copy()


def _safe_output_name(image_path):
    rel = str(image_path).replace("\\", "/")
    digest = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:12]
    return f"{digest}_{Path(rel).name}"


def process_resized_split(split_name, max_side=256, split_dir=DEFAULT_SPLIT_DIR,
                           source_root=DEFAULT_DATA_DIR, output_root=None, quality=92):
    split_dir, source_root = Path(split_dir), Path(source_root)
    output_root = Path(output_root or (source_root / "dataset_256"))
    input_csv = split_dir / f"{split_name}.csv"
    df = pd.read_csv(input_csv).fillna("")
    output_dir = output_root / "images" / split_name
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for i, row in enumerate(df.to_dict("records"), start=1):
        src = resolve_image_path(row["image_path"], source_root)
        out_name = _safe_output_name(row["image_path"])
        dst = output_dir / out_name
        # Resume safely: only skip an existing file if Pillow can fully decode it.
        valid_existing = False
        if dst.is_file():
            try:
                with Image.open(dst) as im:
                    im.verify()
                valid_existing = True
            except Exception:
                dst.unlink(missing_ok=True)
        if not valid_existing:
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            try:
                with Image.open(src) as im:
                    resized = resize_longer_side(im.convert("RGB"), max_side=max_side)
                    resized.save(tmp, format="JPEG", quality=quality, optimize=True)
                tmp.replace(dst)
            finally:
                tmp.unlink(missing_ok=True)
        record = dict(row)
        record["image_path"] = (Path("images") / split_name / out_name).as_posix()
        records.append(record)
        if i % 1000 == 0 or i == len(df):
            print(f"{split_name}: optimized {i}/{len(df)}")
    out_splits = output_root / "splits"
    out_splits.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records, columns=df.columns).to_csv(out_splits / f"{split_name}.csv", index=False)
    print(f"Saved optimized manifest: {out_splits / f'{split_name}.csv'}")
    return out_splits / f"{split_name}.csv"


def build_resized_dataset(max_side=256, split_dir=DEFAULT_SPLIT_DIR,
                          source_root=DEFAULT_DATA_DIR, output_root=None):
    output_root = Path(output_root or (Path(source_root) / "dataset_256"))
    for split in ("train", "val", "test"):
        process_resized_split(split, max_side, split_dir, source_root, output_root)
    # Copy class mapping into the portable optimized dataset when present.
    classes_file = Path(split_dir).parent / "classes.json"
    if classes_file.exists():
        import shutil
        (output_root / "metadata").mkdir(parents=True, exist_ok=True)
        shutil.copy2(classes_file, output_root / "metadata" / "classes.json")
    return output_root
