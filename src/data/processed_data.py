"""End-to-end E1 data pipeline. Configure roots and optional per-split limits here."""
from pathlib import Path
import json
import shutil
from common import DEFAULT_DATA_DIR, DEFAULT_SPLIT_DIR, read_jsonl, write_json
from create_classes import generate_classes_json
from filter_classes import DEFAULT_INCLUDE_CLASSES, filter_classes
from validate_and_download_images import process_split
from create_csvs import build_split_csv
from remove_duplicates import deduplicate_train_split
from resize_dataset import build_resized_dataset
from eda_analysis import run_eda
from dataset_transform import generate_contour_comparison


def run_pipeline(source_root=DEFAULT_DATA_DIR, output_data_root=None,
                 limits=None, include_classes=None, max_side=256,
                 run_eda_after=True, duplicate_threshold=4):
    """Build the complete pipeline.

    limits=None means all records for every split. For a quick test pass,
    use limits={"train": 50, "val": 20, "test": 30}. Missing keys also mean all.
    Limits are applied after class filtering and before image validation.
    """
    source_root = Path(source_root)
    output_data_root = Path(output_data_root or source_root)
    split_dir = output_data_root / "splits"
    report_dir = output_data_root / "reports"
    cache_dir = output_data_root / "cache" / "phash"
    split_dir.mkdir(parents=True, exist_ok=True)
    selected = DEFAULT_INCLUDE_CLASSES if include_classes is None else {x.lower() for x in include_classes}

    raw = {s: read_jsonl(source_root / f"{s}_data.json") for s in ("train", "val", "test")}
    print("Raw split sizes:", {k: len(v) for k, v in raw.items()})
    classes_payload = generate_classes_json(raw["train"], output_data_root / "classes.json", selected)
    class_to_idx = classes_payload["class_to_idx"]

    for split in ("train", "val", "test"):
        filtered = filter_classes(raw[split], selected, class_to_idx)
        limit = None if limits is None else limits.get(split)
        valid = process_split(filtered, split, limit=limit, data_root=source_root,
                              report_dir=report_dir)
        build_split_csv(valid, split, split_dir=split_dir)

    deduplicate_train_split(threshold=duplicate_threshold, split_dir=split_dir,
                            data_root=source_root, cache_dir=cache_dir, report_dir=report_dir)

    optimized_root = output_data_root / "dataset_256"
    build_resized_dataset(max_side=max_side, split_dir=split_dir,
                          source_root=source_root, output_root=optimized_root)
    if run_eda_after:
        run_eda(split_dir=optimized_root / "splits", image_root=optimized_root,
                output_dir=report_dir / "eda")
        generate_contour_comparison(csv_path=optimized_root / "splits" / "train.csv",
                                    out_path=report_dir / "eda" / "contour_crop_before_after.png",
                                    n_samples=5, root_dir=optimized_root)
    print("\nPipeline completed.")
    print(f"Original data root : {source_root}")
    print(f"Optimized data root: {optimized_root}")
    print(f"Optimized splits   : {optimized_root / 'splits'}")
    return optimized_root


if __name__ == "__main__":
    # For a quick smoke test, uncomment the next line:
    run_pipeline(limits={"train": 50, "val": 20, "test": 30})
    # Full dataset run (default):
    # run_pipeline(limits=None)
