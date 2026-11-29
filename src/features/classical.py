"""HOG + HSV histogram classical garment-classification baseline."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import cv2
from PIL import Image, ImageOps
from skimage.feature import hog
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score, classification_report


def letterbox_array(image, size=128, fill=(255, 255, 255)):
    """Aspect-preserving square resize for classical feature extraction."""
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image.astype(np.uint8)).convert("RGB")
    else:
        image = image.convert("RGB")
    contained = ImageOps.contain(image, (size, size), method=Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(contained, ((size-contained.width)//2, (size-contained.height)//2))
    return np.asarray(canvas)


def extract_features(img_rgb_128):
    """Return concatenated HOG and normalized 8x8x8 HSV histogram features."""
    image = np.asarray(img_rgb_128)
    if image.shape[:2] != (128, 128):
        image = letterbox_array(image, size=128)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    hog_vec = hog(gray, orientations=9, pixels_per_cell=(16, 16),
                  cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8],
                        [0, 180, 0, 256, 0, 256]).flatten().astype(np.float32)
    hist /= (hist.sum() + 1e-8)
    return np.concatenate([hog_vec.astype(np.float32), hist])


def load_manifest_features(csv_path, image_root, subset_per_class=1000, seed=42):
    """Extract features from a stratified, per-class capped training manifest."""
    df = pd.read_csv(csv_path)
    if subset_per_class is not None:
        if subset_per_class < 1:
            raise ValueError("subset_per_class must be positive or None")
        sampled = []
        for _, group in df.groupby("label_idx", sort=True):
            sampled.append(group.sample(n=min(len(group), subset_per_class), random_state=seed))
        df = pd.concat(sampled, ignore_index=True) if sampled else df.iloc[0:0].copy()
    root = Path(image_root)
    features, labels = [], []
    for i, row in enumerate(df.to_dict("records"), start=1):
        path = Path(row["image_path"])
        if not path.is_absolute():
            path = root / path
        with Image.open(path) as im:
            arr = letterbox_array(im, 128)
        features.append(extract_features(arr))
        labels.append(int(row["label_idx"]))
        if i % 500 == 0 or i == len(df):
            print(f"Feature extraction: {i}/{len(df)}")
    return np.asarray(features, dtype=np.float32), np.asarray(labels, dtype=np.int64)


def fit_classical_baseline(X_train, y_train, cv_splits=5, seed=42, pca_components=256):
    """Grid-search C using macro-F1; returns fitted GridSearchCV."""
    min_fold_train = len(y_train) - int(np.ceil(len(y_train) / cv_splits))
    n_components = min(pca_components, X_train.shape[1], min_fold_train)
    if n_components < 1:
        raise ValueError("Not enough training samples for PCA/CV")
    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("pca", PCA(n_components=n_components, random_state=seed)),
        ("svm", LinearSVC(max_iter=10000, random_state=seed)),
    ])
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=seed)
    search = GridSearchCV(pipeline, {"svm__C": [0.01, 0.1, 1.0]},
                          scoring="f1_macro", cv=cv, n_jobs=-1, refit=True,
                          return_train_score=True)
    search.fit(X_train, y_train)
    return search


def evaluate_classifier(model, X_test, y_test):
    pred = model.predict(X_test)
    scores = model.decision_function(X_test)
    labels = np.unique(y_test)
    result = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "f1_macro": float(f1_score(y_test, pred, average="macro")),
        "f1_weighted": float(f1_score(y_test, pred, average="weighted")),
        "top2_accuracy": float(top_k_accuracy_score(y_test, scores, k=2, labels=model.classes_)),
        "classification_report": classification_report(y_test, pred, output_dict=True, zero_division=0),
    }
    return result


def run_svm_baseline(train_csv, test_csv, image_root, output_dir,
                     subset_per_class=1000, seed=42, cv_splits=5):
    """Train/CV on a capped train subset and evaluate on the full test manifest."""
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    X_train, y_train = load_manifest_features(train_csv, image_root, subset_per_class, seed)
    search = fit_classical_baseline(X_train, y_train, cv_splits, seed)
    pd.DataFrame(search.cv_results_).to_csv(output_dir / "cv_results.csv", index=False)

    # Test features are intentionally extracted from the entire official test CSV.
    X_test, y_test = load_manifest_features(test_csv, image_root, subset_per_class=None, seed=seed)
    metrics = evaluate_classifier(search.best_estimator_, X_test, y_test)
    metrics["best_params"] = search.best_params_
    metrics["best_cv_macro_f1"] = float(search.best_score_)
    metrics["train_samples"] = int(len(y_train))
    metrics["test_samples"] = int(len(y_test))
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return search, metrics
