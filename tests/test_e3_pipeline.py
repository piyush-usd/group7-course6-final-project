"""Tests for the E3 pieces after evaluate.py: training wrapper, Grad-CAM, error analysis, report.

The end-to-end tests use the small committed sample in data/dataset_256 and untrained
models on CPU, so they check wiring, not accuracy.
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest
import torch

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset_transform import get_dataloader  # noqa: E402
from src.eval.error_analysis import misclassified, most_confused_pairs, plot_misclassified_grid  # noqa: E402
from src.eval.evaluate import evaluate_checkpoints, evaluate_model, loader_image_paths  # noqa: E402
from src.eval.report import build_report, load_all_metrics, normalise_metrics  # noqa: E402
from src.models.factory import build_model  # noqa: E402

DATA = ROOT / "data" / "dataset_256"
CLASSES = ["blouse", "dhoti_pants", "dupattas", "gowns", "leggings_and_salwars",
           "lehenga", "palazzos", "petticoats", "saree", "women_kurta"]
CPU = torch.device("cpu")
needs_sample = pytest.mark.skipif(not (DATA / "splits" / "test.csv").exists(), reason="sample data missing")


def sample_loader(split="test", per_class=2, shuffle=False):
    dl = get_dataloader(split, batch_size=8, train=shuffle, subset=per_class, num_workers=0,
                        split_dir=DATA / "splits", root_dir=DATA, gpu_aug=True)
    return dl


# ---------- error analysis ----------

def test_most_confused_pairs_ranks_off_diagonal():
    cm = [[5, 3, 0], [1, 4, 0], [0, 6, 2]]
    df = most_confused_pairs(cm, ["a", "b", "c"], top_k=2)
    assert list(zip(df["true"], df["predicted"])) == [("c", "b"), ("a", "b")]
    assert df.loc[0, "rate"] == pytest.approx(6 / 8)


def test_misclassified_picks_most_confident_errors():
    df = pd.DataFrame({"y_true": [0, 0, 1, 1], "y_pred": [1, 0, 0, 0], "confidence": [0.4, 0.9, 0.8, 0.6]})
    picked = misclassified(df, n=2)
    assert picked["confidence"].tolist() == [0.8, 0.6]


# ---------- report ----------

def test_svm_metrics_are_normalised():
    svm = {"accuracy": 0.67, "f1_macro": 0.66, "top2_accuracy": 0.8, "test_samples": 4,
           "classification_report": {"0": {"f1-score": 0.5}, "1": {"f1-score": 0.7}, "macro avg": {}}}
    m = normalise_metrics(svm, ["a", "b"])
    assert m["macro_f1"] == 0.66 and m["n_samples"] == 4
    assert m["per_class"]["a"]["f1-score"] == 0.5 and "macro avg" in m["per_class"]


def fake_metrics(acc, params=None):
    cm = np.diag([3] * len(CLASSES)).tolist()
    cm[8][5] = 1  # one saree called lehenga
    m = {"split": "test", "accuracy": acc, "macro_f1": acc - 0.01, "top2_accuracy": acc + 0.05,
         "class_names": CLASSES, "confusion_matrix": cm,
         "per_class": {c: {"f1-score": acc} for c in CLASSES}}
    if params:
        m.update(params=params, inference_ms_per_image=3.0, train_time_sec=600)
    return m


def test_build_report_writes_everything(tmp_path):
    for name, m in {"efficientnet_b0": fake_metrics(0.9, 4_000_000),
                    "small_cnn": fake_metrics(0.8, 1_000_000)}.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "metrics.json").write_text(json.dumps(m))
    (tmp_path / "svm_hog").mkdir()
    (tmp_path / "svm_hog" / "metrics.json").write_text(json.dumps(
        {"accuracy": 0.67, "f1_macro": 0.66, "classification_report": {"0": {"f1-score": 0.6}}}))

    assert list(load_all_metrics(tmp_path, CLASSES)) == ["svm_hog", "small_cnn", "efficientnet_b0"]
    paths = build_report(tmp_path, CLASSES)
    for key in ["comparison", "metric_bars", "per_class_f1_heatmap", "confusion_matrices",
                "accuracy_vs_params", "confused_pairs"]:
        assert paths[key].exists(), key
    table = pd.read_csv(paths["comparison"])
    assert table["Model"].tolist() == ["SVM (HOG + HSV)", "Small CNN", "EfficientNet-B0"]
    pairs = pd.read_csv(paths["confused_pairs"])
    assert {"saree", "lehenga"} <= set(pairs["true"]) | set(pairs["predicted"])


# ---------- end to end on the committed sample ----------

@needs_sample
def test_shuffled_loader_has_no_paths():
    assert loader_image_paths(sample_loader("train", shuffle=True)) is None


@needs_sample
def test_evaluate_then_error_grid_and_gradcam(tmp_path):
    pytest.importorskip("pytorch_grad_cam")
    from src.eval.gradcam import gradcam_grid, pick_examples

    loader = sample_loader()
    model = build_model("small_cnn", num_classes=10)
    m = evaluate_model(model, loader, "small_cnn", CLASSES, tmp_path, time_inference=False, device=CPU)
    preds = pd.read_csv(tmp_path / "small_cnn" / "predictions.csv")
    assert len(preds) == m["n_samples"] == 20
    assert preds["image_path"].tolist() == loader.dataset.df["image_path"].tolist()

    plot_misclassified_grid(preds, CLASSES, DATA, tmp_path / "errors.png")
    assert (tmp_path / "errors.png").exists()

    effnet = build_model("efficientnet_b0", num_classes=10, pretrained=False)
    examples = pick_examples(preds, n_correct=1, n_wrong=1)
    gradcam_grid({"small_cnn": model, "efficientnet_b0": effnet}, examples, CLASSES, DATA,
                 tmp_path / "gradcam.png", device=CPU)
    assert (tmp_path / "gradcam.png").exists()


@needs_sample
def test_two_stage_training_then_final_run(tmp_path):
    from src.train.modern import train_efficientnet_b0

    dl = sample_loader("train", per_class=1, shuffle=True)
    val = sample_loader("val", per_class=1)
    one_epoch = {"efficientnet_b0_stage1": {"epochs": 1}, "efficientnet_b0_stage2": {"epochs": 1}}
    _, h1, h2 = train_efficientnet_b0(dl, val, 10, results_dir=tmp_path, cfg=one_epoch, pretrained=False)
    assert len(h1) == len(h2) == 1
    assert (tmp_path / "efficientnet_b0_stage2" / "best.pt").exists()

    out = evaluate_checkpoints(sample_loader(per_class=1), CLASSES, tmp_path, device=CPU)
    assert list(out) == ["efficientnet_b0"]  # the others have no checkpoint and are skipped
    saved = json.loads((tmp_path / "efficientnet_b0" / "metrics.json").read_text())
    assert saved["train_time_sec"] > 0 and saved["params"] > 4_000_000


# ---------- Colab data helper (no downloads) ----------

def test_find_dataset_root_handles_zip_layouts(tmp_path):
    from src.data.colab_data import find_dataset_root, prepare_dataset

    assert find_dataset_root(tmp_path / "missing") is None
    root = tmp_path / "vm" / "dataset" / "dataset_256"
    (root / "splits").mkdir(parents=True)
    (root / "images").mkdir()
    (root / "splits" / "train.csv").write_text("image_path,label_idx\n")
    assert find_dataset_root(tmp_path / "vm") == root
    # already on the VM -> reused, nothing downloaded
    assert prepare_dataset(tmp_path / "drive", ROOT, work_dir=tmp_path / "vm") == root
