"""End-to-end Engineer 1 data pipeline with deterministic stratified quick-test limits."""
from collections import Counter
import csv
import math
import random
from pathlib import Path

import features
from common import DEFAULT_DATA_DIR, DEFAULT_SPLIT_DIR, read_jsonl, write_json
from create_classes import generate_classes_json
from filter_classes import DEFAULT_INCLUDE_CLASSES, filter_classes
from validate_and_download_images import process_split
from create_csvs import build_split_csv
from remove_duplicates import deduplicate_train_split
from resize_dataset import build_resized_dataset
from eda_analysis import run_eda
from dataset_transform import generate_contour_comparison
from features.classical import run_svm_baseline


def _stratified_limit_records(records, limit, split_name, seed=42):
    """Select at most ``limit`` records while representing every available class.

    Sampling is proportional to the class distribution, with a minimum quota of
    one record per class. The largest-remainder allocation makes the final sample
    size equal to ``limit`` whenever enough records are available.

    If ``limit`` is None (or is >= the number of records), all records are kept.
    """
    records = list(records)

    if limit is None:
        return records
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValueError(f"limits['{split_name}'] must be None or a positive integer")
    if limit >= len(records):
        return records

    groups = {}
    for row in records:
        label = str(row.get("class_label", "")).strip().lower()
        if not label:
            raise ValueError(
                f"{split_name} contains a record without class_label; "
                "cannot create a stratified sample."
            )
        groups.setdefault(label, []).append(row)

    class_names = sorted(groups)
    class_count = len(class_names)
    if class_count < 2:
        raise ValueError(
            f"Cannot create a multi-class {split_name} sample: "
            f"the filtered data contains only {class_count} class. "
            "Check include_classes and the source JSONL data."
        )
    if limit < class_count:
        raise ValueError(
            f"The {split_name} limit ({limit}) is smaller than the number of "
            f"available classes ({class_count}). Increase the limit to at least "
            f"{class_count} so every class can be represented."
        )

    # Start with one example per class, then distribute the remaining quota
    # proportionally to the number of records still available in each class.
    quotas = {name: 1 for name in class_names}
    remaining = limit - class_count
    while remaining > 0:
        capacity = {name: len(groups[name]) - quotas[name] for name in class_names}
        total_capacity = sum(capacity.values())
        if total_capacity <= 0:
            break

        ideal = {
            name: remaining * capacity[name] / total_capacity
            for name in class_names
        }
        added_this_round = 0
        fractions = []

        for name in class_names:
            exact = ideal[name]
            add = min(capacity[name], math.floor(exact))
            if add > 0:
                quotas[name] += add
                remaining -= add
                added_this_round += add
            fractions.append((exact - math.floor(exact), name))

        if remaining <= 0:
            break

        # Distribute rounding leftovers by largest fractional remainder.
        for _, name in sorted(fractions, key=lambda item: (-item[0], item[1])):
            if remaining <= 0:
                break
            if quotas[name] < len(groups[name]):
                quotas[name] += 1
                remaining -= 1
                added_this_round += 1

        if added_this_round == 0:
            break

    rng = random.Random(seed)
    selected = []
    for name in class_names:
        class_rows = groups[name]
        quota = quotas[name]
        selected.extend(rng.sample(class_rows, k=quota))

    rng.shuffle(selected)
    distribution = Counter(str(row["class_label"]).strip().lower() for row in selected)
    print(
        f"{split_name}: stratified quick sample {len(selected)}/{len(records)} records; "
        f"classes={len(distribution)}; distribution={dict(sorted(distribution.items()))}"
    )
    return selected


def run_pipeline(source_root=DEFAULT_DATA_DIR, output_data_root=None,
                 limits=None, include_classes=None, max_side=256,
                 run_eda_after=True, duplicate_threshold=4, seed=42):
    """Build the complete pipeline.

    ``limits=None`` processes all records for every split.
    Example quick test: ``limits={"train": 2000, "val": 300, "test": 500}``.

    Integer limits are applied after class filtering using deterministic,
    proportional stratified sampling. Every class available in that split is
    represented at least once (provided the limit is >= the number of classes).
    Image validation/download then runs on the sampled records.
    """
    source_root = Path(source_root)
    output_data_root = Path(output_data_root or source_root)
    split_dir = output_data_root / "splits"
    report_dir = output_data_root / "reports"
    cache_dir = output_data_root / "cache" / "phash"
    split_dir.mkdir(parents=True, exist_ok=True)
    selected_classes = (
        DEFAULT_INCLUDE_CLASSES
        if include_classes is None
        else {str(x).strip().lower() for x in include_classes}
    )

    raw = {
        split: read_jsonl(source_root / f"{split}_data.json")
        for split in ("train", "val", "test")
    }
    print("Raw split sizes:", {name: len(rows) for name, rows in raw.items()})

    classes_payload = generate_classes_json(
        raw["train"], output_data_root / "classes.json", selected_classes
    )
    class_to_idx = classes_payload["class_to_idx"]

    for split in ("train", "val", "test"):
        filtered = filter_classes(raw[split], selected_classes, class_to_idx)
        filtered_distribution = Counter(
            str(row["class_label"]).strip().lower() for row in filtered
        )
        print(
            f"\n{split}: after class filtering: {len(filtered)} records; "
            f"classes={len(filtered_distribution)}; "
            f"distribution={dict(sorted(filtered_distribution.items()))}"
        )

        limit = None if limits is None else limits.get(split)
        selected_records = _stratified_limit_records(
            filtered, limit, split_name=split, seed=seed
        )

        # Selection has already been stratified; do not apply a second first-N
        # slice inside process_split.
        valid = process_split(
            selected_records,
            split,
            limit=None,
            data_root=source_root,
            report_dir=report_dir,
        )

        valid_distribution = Counter(
            str(row["class_label"]).strip().lower() for row in valid
        )
        print(
            f"{split}: after image validation: {len(valid)} records; "
            f"classes={len(valid_distribution)}; "
            f"distribution={dict(sorted(valid_distribution.items()))}"
        )
        if split == "train" and len(valid_distribution) < 2:
            raise ValueError(
                "Training split contains fewer than 2 classes after image validation. "
                "Check the per-class validation report and image_url availability; "
                "a multi-class classifier cannot be trained from this manifest."
            )

        build_split_csv(valid, split, split_dir=split_dir)

    deduplicate_train_split(
        threshold=duplicate_threshold,
        split_dir=split_dir,
        data_root=source_root,
        cache_dir=cache_dir,
        report_dir=report_dir,
    )

    # Deduplication removes training examples that overlap with validation/test.
    # Confirm that the final training manifest is still multi-class.
    with (split_dir / "train.csv").open("r", newline="", encoding="utf-8") as csv_file:
        final_train_distribution = Counter(
            (row.get("class_label") or "").strip().lower()
            for row in csv.DictReader(csv_file)
            if (row.get("class_label") or "").strip()
        )
    print(
        "Training classes after deduplication:",
        dict(sorted(final_train_distribution.items())),
    )
    if len(final_train_distribution) < 2:
        raise ValueError(
            "The final training CSV contains fewer than 2 classes after deduplication. "
            "Review duplicate_report.json and the original split distribution."
        )

    optimized_root = output_data_root / "dataset_256"
    build_resized_dataset(
        max_side=max_side,
        split_dir=split_dir,
        source_root=source_root,
        output_root=optimized_root,
    )

    if run_eda_after:
        run_eda(
            split_dir=optimized_root / "splits",
            image_root=optimized_root,
            output_dir=report_dir / "eda",
        )
        generate_contour_comparison(
            csv_path=optimized_root / "splits" / "train.csv",
            out_path=report_dir / "eda" / "contour_crop_before_after.png",
            n_samples=5,
            root_dir=optimized_root,
        )

    print("\nPipeline completed.")
    print(f"Original data root : {source_root}")
    print(f"Optimized data root: {optimized_root}")
    print(f"Optimized splits   : {optimized_root / 'splits'}")
    return optimized_root


if __name__ == "__main__":
    # Quick test
    run_pipeline(limits={"train": 2000, "val": 300, "test": 500})
    # Full dataset: run_pipeline(limits=None)
    # run_pipeline(limits=None)

    # Update these paths according to your project
    DATA_DIR = DEFAULT_DATA_DIR/"dataset_256"
    OUTPUT_DIR = Path("outputs/classical_baseline")

    search, metrics = run_svm_baseline(
        train_csv=DATA_DIR / "splits/train.csv",
        test_csv=DATA_DIR / "splits/test.csv",
        image_root=DATA_DIR,
        output_dir=OUTPUT_DIR,
        subset_per_class=1000,
        seed=42,
        cv_splits=5
    )

    print("\nBest Parameters:", search.best_params_)
    print("Best CV Macro F1:", search.best_score_)
    print("\nTest Results:")
    print("Accuracy:", metrics["accuracy"])
    print("Macro F1:", metrics["f1_macro"])
    print("Weighted F1:", metrics["f1_weighted"])
    print("Top-2 Accuracy:", metrics["top2_accuracy"])
