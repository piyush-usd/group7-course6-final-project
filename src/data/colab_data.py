"""Colab only: put the full resized dataset (dataset_256) on the Colab VM.

1. Already on the VM from earlier in this session -> use it.
2. <drive_dir>/dataset_256.zip exists -> unzip it (a minute or two).
3. Otherwise rebuild it with Engineer 1's pipeline (downloads every image from its
   URL, validates, dedups, resizes; expect about an hour), then save
   dataset_256.zip to Drive so later sessions only need step 2.
"""
from pathlib import Path
import shutil
import sys
import zipfile


def find_dataset_root(base):
    """Folder holding splits/train.csv and images/ (the zip may or may not have a top-level dir)."""
    base = Path(base)
    if not base.exists():
        return None
    for csv in sorted(base.rglob("splits/train.csv")):
        if (csv.parent.parent / "images").is_dir():
            return csv.parent.parent
    return None


def build_with_pipeline(project_root, work_dir, limits=None):
    """Run E1's run_pipeline() on the repo's JSONL manifests. Returns the dataset_256 path."""
    project_root, raw = Path(project_root), Path(work_dir) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        shutil.copy2(project_root / "data" / f"{split}_data.json", raw / f"{split}_data.json")
    for p in (project_root / "src" / "data", project_root / "src"):  # the pipeline uses flat imports
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from processed_data import run_pipeline
    return Path(run_pipeline(source_root=raw, output_data_root=raw, limits=limits,
                             run_eda_after=False, duplicate_threshold=4))


def prepare_dataset(drive_dir, project_root, work_dir="/content/indofashion", save_zip=True, limits=None):
    """Return the dataset_256 root. limits (e.g. {"train": 200, "val": 50, "test": 50}) is only for a quick check."""
    drive_dir, work_dir = Path(drive_dir), Path(work_dir)
    root = find_dataset_root(work_dir / "dataset")
    if root is not None:
        print("Dataset already on this VM:", root)
        return root

    zip_path = drive_dir / "dataset_256.zip"
    if zip_path.exists():
        print(f"Unzipping {zip_path} ...")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(work_dir / "dataset")
        return find_dataset_root(work_dir / "dataset")

    print("No dataset_256.zip on Drive: rebuilding with the data pipeline (about an hour).")
    built = build_with_pipeline(project_root, work_dir, limits)
    target = work_dir / "dataset" / "dataset_256"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(built), str(target))
    if save_zip and limits is None:
        print("Saving dataset_256.zip to Drive for next time ...")
        tmp = shutil.make_archive(str(work_dir / "dataset_256"), "zip", root_dir=target.parent, base_dir=target.name)
        shutil.copy2(tmp, zip_path)
    return target
