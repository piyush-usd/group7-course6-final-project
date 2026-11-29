# IndoFashion — Engineer 1 Data Pipeline

## 1. Purpose

This project contains the **Engineer 1 data preparation pipeline** for the IndoFashion garment-classification project. It prepares the original train, validation, and test data for downstream model development and produces:

- Filtered and validated image manifests for train, validation, and test.
- A consistent, zero-based mapping between garment classes and numeric labels.
- A cross-split perceptual-hash (pHash) duplicate report.
- A resized, model-ready dataset with a maximum image side of 256 pixels.
- EDA charts and reports describing the prepared dataset.
- A shared PyTorch Dataset/DataLoader interface for Engineers 2 and 3.

The pipeline preserves the official train/validation/test split. It removes cross-split duplicate **training records** while leaving validation and test records unchanged.

---

## 2. Original and processed image folders

The project intentionally keeps two image folders. They contain two representations of the same source records; they are not two separate datasets.

```text
 data/
 ├── Images/                         # Original downloaded images
 │   ├── train/
 │   ├── val/
 │   └── test/
 │
 └── dataset_256/                    # Resized model-ready copies
     ├── images/
     │   ├── train/
     │   ├── val/
     │   └── test/
     ├── splits/
     │   ├── train.csv
     │   ├── val.csv
     │   └── test.csv
     └── metadata/
         └── classes.json
```

### `data/Images/` — original source images

- The JSONL files contain an `image_url` and a relative `image_path` for each record.
- The validation/download stage uses `image_url` to retrieve the image.
- The downloaded bytes are checked to confirm that they are a valid, fully decodable image.
- Only a successfully validated image is saved to its corresponding path under `data/Images/`.
- Existing source images may be downloaded again by the current URL-validation implementation; the URL is treated as the source of truth.
- These original files are used for duplicate detection and for creating the resized copies.

### `data/dataset_256/images/` — resized images

- Contains the resized copies generated from the original images.
- The longer side is reduced to at most 256 pixels. Smaller images are not enlarged.
- The aspect ratio is preserved; the image is not square-cropped at this stage.
- The output is split into train, validation, and test folders.
- This is the image directory that Engineers 2 and 3 should attach/use for training and evaluation.

**Storage note:** Keeping both folders uses more disk space, but retains the original data so the resized dataset can be regenerated later. Deduplication changes the training manifest; it does not delete original image files from `data/Images/`.

---

## 3. Expected input files and record format

Place these files under the source data directory:

```text
 data/
 ├── train_data.json
 ├── val_data.json
 ├── test_data.json
 └── Images/
```

The JSON files are **JSON Lines (JSONL)**: each line contains one JSON object. The loader reads them with `pandas.read_json(..., lines=True)`.

A record can contain fields such as:

```json
{
  "image_url": "https://example.com/product-image.jpg",
  "image_path": "images/train/0.jpeg",
  "brand": "Example Brand",
  "product_title": "Women's garment product title",
  "class_label": "saree",
  "color": null
}
```

The important fields for this pipeline are:

| Field | Purpose |
|---|---|
| `image_url` | URL used to retrieve and validate the image |
| `image_path` | Relative destination path for the original image |
| `class_label` | Text garment category used for filtering and class mapping |
| `brand`, `product_title`, `color`, etc. | Additional metadata retained in the valid record |
| `label_idx` | Numeric class ID added by the pipeline |

The path in the JSONL may use the lowercase prefix `images/`, while the actual source folder is named `Images/`. The path resolver in the storage-aware code supports this casing difference and targets the existing original-image folder rather than creating a second lowercase folder.

---

## 4. Environment setup

Run the commands from the project root (the directory containing `src/` and `requirements.txt`).

### 4.1 Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install requests
```

`requests` is needed by the image URL download stage. If it is already installed in the environment, the final command will simply confirm that dependency is available.

### 4.2 Check the project structure

```text
indofashion_project/
├── README.md
├── requirements.txt
├── indofashion_implementation_plan.md
└── src/
    ├── data/
    │   ├── common.py
    │   ├── processed_data.py
    │   ├── filter_classes.py
    │   ├── create_classes.py
    │   ├── validate_and_download_images.py
    │   ├── create_csvs.py
    │   ├── remove_duplicates.py
    │   ├── resize_dataset.py
    │   ├── eda_analysis.py
    │   ├── dataset_transform.py
    │   └── load_dataset.py
    └── features/
        └── classical.py
```

The default data directory is `project_root/data`. If your data is mounted somewhere else (for example, in a Kaggle Notebook), pass that mounted directory as `source_root` when calling `run_pipeline()`.

---

## 5. Run the pipeline

The complete workflow is orchestrated by `src/data/processed_data.py`.

### 5.1 Quick test — recommended first run

Use a small sample to verify the environment, URL access, image paths, output folders, and EDA before processing the full dataset.

```python
from src.data.processed_data import run_pipeline

run_pipeline(
    limits={
        "train": 50,
        "val": 20,
        "test": 30,
    }
)
```

The limits are applied **after class filtering and before image download/validation**. They are per split, not per class. The pipeline processes at most 50 filtered train records, 20 validation records, and 30 test records in this example. Some records may be dropped if their URL is unavailable or the downloaded content is not a valid image.

### 5.2 Full dataset run

After the quick test succeeds, run all filtered records:

```python
from src.data.processed_data import run_pipeline

run_pipeline(limits=None)
```

`limits=None` is the full-data mode. It does not mean zero records or use a default sample size. With the supplied IndoFashion dataset, this may involve downloading and processing a large number of images (approximately 106K before class filtering and image validation).

### 5.3 Custom sample sizes

You can set independent limits for each split:

```python
run_pipeline(
    limits={
        "train": 100,
        "val": 50,
        "test": 75,
    }
)
```

If a split key is omitted from the `limits` dictionary, that split is processed without a limit. For example, `limits={"train": 50}` limits only train; validation and test are processed in full.

### 5.4 Optional configuration

```python
run_pipeline(
    source_root="/path/to/data",       # contains the three JSONL files and Images/
    output_data_root=None,              # defaults to source_root
    limits=None,                        # None = all filtered records
    include_classes=None,               # None = configured default class set
    max_side=256,                       # longest resized-image side
    run_eda_after=True,                 # generate EDA after resizing
    duplicate_threshold=4,              # pHash Hamming distance threshold
)
```

When using a non-default `source_root`, ensure that the corresponding output location is writable. The source JSONL paths and image destination paths must be consistent with that root.

---

## 6. Pipeline execution — step by step

The following stages run in this order when `run_pipeline()` is called.

### Step 1 — Load the three source splits

**Module:** `src/data/common.py` and `src/data/processed_data.py`

- Reads `train_data.json`, `val_data.json`, and `test_data.json` as JSONL.
- Prints the number of raw records in each split.
- Keeps the official split boundaries; it does not randomly repartition the dataset.

### Step 2 — Select the garment classes

**Module:** `src/data/filter_classes.py`

The default selected classes are:

- `saree`
- `lehenga`
- `women_kurta`
- `leggings_and_salwars`
- `palazzos`
- `dupattas`
- `blouse`
- `gowns`
- `dhoti_pants`
- `petticoats`

The class names must match the values in the source data. You can supply a different set using `include_classes` in `run_pipeline()`.

Records outside the selected class list are excluded. Labels are normalized to lowercase before matching.

### Step 3 — Generate the class-to-index mapping

**Module:** `src/data/create_classes.py`

- Reads the selected labels found in the training split.
- Sorts the labels to make the mapping deterministic.
- Assigns contiguous, zero-based IDs: `0, 1, 2, ...`.
- Writes `data/classes.json` (or the equivalent output-root location).

The mapping contains `class_to_idx`, `idx_to_class`, `total_classes`, and a compatibility `classes` list. The same mapping is applied to train, validation, and test so a class always has the same numeric ID across splits.

### Step 4 — Download and validate images

**Module:** `src/data/validate_and_download_images.py`

For each selected record within the configured split limit:

1. Reads `image_url` and `image_path`.
2. Requests the image URL using an HTTP session and a request timeout.
3. Checks that the HTTP request succeeded and the response is not empty.
4. Uses Pillow to verify the image structure and fully decode the image bytes.
5. Saves the validated bytes to the destination under the original `Images/` folder. The file is first written to a temporary file and then moved into place, avoiding a partially written final image if the download fails.
6. Reopens and validates the saved local image.
7. Adds the record to the valid-record list only if all checks succeed.

A record is dropped if the path or URL is missing, the request fails, the response is empty, the downloaded content is not a valid image, or the file cannot be saved/validated. The record's other metadata is retained when it is accepted.

A validation report is written for each split:

```text
data/reports/train_validation_report.json
data/reports/val_validation_report.json
data/reports/test_validation_report.json
```

The report includes records considered, valid records, dropped records, dropped counts by class, example failures, and the applied limit.

### Step 5 — Write the initial split manifests

**Module:** `src/data/create_csvs.py`

Creates:

```text
data/splits/train.csv
data/splits/val.csv
data/splits/test.csv
```

The CSVs contain the core fields `image_path`, `image_url`, `class_label`, and `label_idx`. The image path refers to the original image under the source data root. The URL and label metadata are retained for traceability.

### Step 6 — Detect cross-split duplicates

**Module:** `src/data/remove_duplicates.py`

The dataset may contain the same or visually near-identical product image in more than one split. To reduce train/evaluation leakage:

1. Computes a 64-bit perceptual hash (pHash) for each image in train, validation, and test.
2. Compares train hashes against the combined validation and test hashes.
3. Uses a Hamming-distance threshold of `4` by default. A distance less than or equal to the threshold is treated as a duplicate match.
4. Uses a band-based candidate index and exact XOR/popcount distance checks to avoid building a huge all-pairs comparison matrix.
5. Removes matching rows from **train.csv only**.
6. Leaves `val.csv` and `test.csv` unchanged so the official evaluation splits remain intact.

The pHash values are cached under `data/cache/phash/`. A cache is reused only when the manifest and source-file size/modified-time signature still matches. A duplicate summary is written to:

```text
data/reports/duplicate_report.json
```

**Important:** This step removes duplicate training entries from the manifest. It does not delete their physical image files from `data/Images/`. Some original files may therefore remain on disk without appearing in the final train manifest.

### Step 7 — Create the 256-pixel dataset

**Module:** `src/data/resize_dataset.py`

For each row remaining in the deduplicated train manifest and every validation/test row:

1. Opens the original image from `data/Images/`.
2. Converts it to RGB.
3. Resizes it so the longer side is at most 256 pixels, preserving aspect ratio.
4. Does not enlarge an image that is already smaller than 256 pixels on its longest side.
5. Saves a JPEG copy under `data/dataset_256/images/<split>/`.
6. Writes a corresponding optimized manifest under `data/dataset_256/splits/`.

The output filename includes a hash of the original relative path to avoid collisions when different source folders contain the same filename. The resize stage can reuse an existing output image if it passes its existing-file verification check.

The class mapping is copied to:

```text
data/dataset_256/metadata/classes.json
```

### Step 8 — Run EDA on the prepared dataset

**Module:** `src/data/eda_analysis.py` and `src/data/dataset_transform.py`

When `run_eda_after=True`, EDA runs against the optimized manifests and optimized images. It generates available outputs under:

```text
data/reports/eda/
```

Outputs include:

- `class_counts_by_split.csv` — class counts for train, validation, and test.
- `class_distribution.png` — class distribution chart, when usable records are available.
- `sample_grid.png` — sample image grid from the training split, when images are available.
- `image_dimensions_sample.csv` — sampled image width, height, aspect ratio, and border brightness.
- `aspect_ratio.png` — sampled aspect-ratio histogram.
- `contour_crop_before_after.png` — visual comparison of original images and contour-cropped versions.

The EDA code handles empty quick-test manifests by warning and skipping plots that cannot be generated. If an expected chart is missing, inspect the split CSVs and validation reports first.

---

## 7. Output directory summary

After a successful full run, the important generated files are organized as follows:

```text
 data/
 ├── train_data.json
 ├── val_data.json
 ├── test_data.json
 ├── Images/
 │   ├── train/
 │   ├── val/
 │   └── test/
 ├── classes.json
 ├── splits/                         # Validated manifests before deduplication
 │   ├── train.csv                   # Train rows after deduplication
 │   ├── val.csv
 │   └── test.csv
 ├── cache/
 │   └── phash/                      # Cached pHash arrays
 ├── reports/
 │   ├── train_validation_report.json
 │   ├── val_validation_report.json
 │   ├── test_validation_report.json
 │   ├── duplicate_report.json
 │   └── eda/
 │       ├── class_counts_by_split.csv
 │       ├── class_distribution.png
 │       ├── sample_grid.png
 │       ├── image_dimensions_sample.csv
 │       ├── aspect_ratio.png
 │       └── contour_crop_before_after.png
 └── dataset_256/
     ├── images/
     │   ├── train/
     │   ├── val/
     │   └── test/
     ├── splits/
     │   ├── train.csv
     │   ├── val.csv
     │   └── test.csv
     └── metadata/
         └── classes.json
```

Some EDA image files may be absent when the corresponding split has no valid records; the script emits a warning in that case.

---

## 8. Handoff to Engineers 2 and 3

Engineers 2 and 3 should use the **optimized dataset**, not the original images folder. Publish or attach `data/dataset_256/` as the shared prepared dataset.

Example usage:

```python
from pathlib import Path
from src.data.dataset_transform import get_dataloader, get_class_weights

OPT = Path("/path/to/dataset_256")

train_loader = get_dataloader(
    "train",
    batch_size=64,
    train=True,
    split_dir=OPT / "splits",
    root_dir=OPT,
)

val_loader = get_dataloader(
    "val",
    batch_size=64,
    train=False,
    split_dir=OPT / "splits",
    root_dir=OPT,
)

test_loader = get_dataloader(
    "test",
    batch_size=64,
    train=False,
    split_dir=OPT / "splits",
    root_dir=OPT,
)

class_weights = get_class_weights(OPT / "splits" / "train.csv")
```

### Data loader behavior

- Reads the optimized CSV manifests.
- Opens images relative to `root_dir` using the manifest's `image_path`.
- Converts images to RGB and applies letterbox resizing to `224 × 224` at model-input time.
- Applies random horizontal flip and color jitter to training images.
- Applies deterministic letterbox resizing to validation and test images.
- Normalizes using ImageNet mean and standard deviation.
- Does not use random cropping, to avoid cutting off garment edges and hems.
- Can optionally apply the provided contour crop function (`crop=True`).
- `subset=N` selects up to N images per class for a smaller development run; it is separate from the pipeline's per-split record limits.

Use the `classes.json` mapping when translating model predictions back to garment class names.

---

## 9. Reports and checks after a run

Before starting model training, check the following:

1. **Validation reports:** confirm that the number of valid images is reasonable and review the dropped examples/reasons.
2. **Split manifests:** confirm that train, validation, and test CSVs are non-empty and contain the expected classes.
3. **Class mapping:** verify that `classes.json` has the expected number of classes and contiguous IDs starting at zero.
4. **Duplicate report:** check `train_removed`, `train_after`, `val_unchanged`, and `test_unchanged`.
5. **Resized output:** confirm that all three optimized split directories and their CSVs were created.
6. **EDA:** inspect class distribution and sample images to ensure labels and image contents look correct.
7. **Data loader smoke test:** create a small loader and confirm that a batch has image tensors and valid numeric labels.

Useful quick checks:

```python
import json
import pandas as pd
from pathlib import Path

DATA = Path("data")
OPT = DATA / "dataset_256"

for split in ("train", "val", "test"):
    csv_path = OPT / "splits" / f"{split}.csv"
    df = pd.read_csv(csv_path)
    print(f"{split}: {len(df)} records")
    if not df.empty:
        print(df["class_label"].value_counts())

with (OPT / "metadata" / "classes.json").open() as f:
    classes = json.load(f)
print("Number of classes:", classes["total_classes"])
print("Class mapping:", classes["class_to_idx"])
```

---

## 10. Important operational notes

- **Network access:** the image-validation stage makes HTTP requests to the `image_url` values. The runtime must have internet access and the image host must allow the requests.
- **Long-running full run:** downloading, decoding, hashing, resizing, and EDA over the full dataset can take substantial time. Run the quick test first and ensure the runtime has sufficient disk space.
- **Disk usage:** both original and resized image copies are retained by design. Check available storage before running the full dataset.
- **Reruns:** the pHash stage has a signature-based cache, and the resize stage can reuse valid output files. The URL validation stage checks the URL and downloads its content as part of validation.
- **Partial failures:** failed image URLs are recorded in the per-split validation reports. A failed record is excluded from the generated manifest.
- **Deduplication policy:** only train records that match validation/test images within the configured pHash threshold are removed. Validation and test are intentionally not modified.
- **No automatic source cleanup:** duplicate source files are not deleted. Do not manually remove original files until you have verified the optimized dataset and its manifests.
- **Class selection:** if you change `include_classes`, regenerate the pipeline outputs and use the resulting `classes.json` with all downstream models.

---

## 11. Troubleshooting

### A split CSV contains zero rows

- Check that the source JSONL file has records and is being read from the expected `source_root`.
- Check that `include_classes` matches the exact class names in `class_label` (matching is case-insensitive after trimming).
- Open the corresponding `*_validation_report.json` and inspect `dropped_per_class` and `dropped_examples`.
- Check whether the image URLs are reachable from the runtime.

### Image download or validation failures

- Inspect the `reason` field in the validation report.
- Confirm that `image_url` is present and is a direct image URL accessible from the runtime.
- Confirm that `image_path` is present and that the data directory is writable.
- Retry only after addressing network, host access, or storage issues.

### EDA says there is no numeric data to plot

- Confirm that all three optimized CSV manifests exist.
- Check their row counts and `class_label` values.
- Review the validation reports to see whether images were dropped before manifest creation.
- The updated EDA implementation skips class plotting when all manifests are empty or labels are blank, and writes an empty class-count CSV to make the condition visible.

### Missing image while creating the resized dataset

- Confirm that the original image exists under `data/Images/` at the relative path referenced by the pre-deduplication split CSV.
- Review the validation report and ensure that the source path casing resolves to the existing `Images/` directory.
- Confirm that the original image has not been manually deleted between validation and resizing.

---

## 12. Engineer 1 completion checklist

- [ ] Train, validation, and test JSONL files loaded successfully.
- [ ] Selected garment classes and class mapping generated.
- [ ] Images downloaded from `image_url` and validated.
- [ ] Per-split validation reports generated and reviewed.
- [ ] Initial split CSV manifests generated.
- [ ] Cross-split pHash duplicate check completed.
- [ ] Duplicate report reviewed; only train rows removed.
- [ ] Resized train, validation, and test images generated under `dataset_256/images/`.
- [ ] Optimized split CSVs and class metadata generated.
- [ ] EDA reports generated and visually checked.
- [ ] DataLoader smoke test completed.
- [ ] `dataset_256/` shared with Engineers 2 and 3.

**Final handoff:** share the complete `data/dataset_256/` directory (images, splits, and metadata) with Engineers 2 and 3. Keep the original `data/Images/` directory and the reports/cache for reproducibility and audit purposes.
