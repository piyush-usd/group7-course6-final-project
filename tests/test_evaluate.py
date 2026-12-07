import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.evaluate import (  # noqa: E402
    compute_metrics,
    count_params,
    measure_inference_ms,
    predict,
    save_metrics,
    training_time_sec,
)

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
CPU = torch.device("cpu")


def tiny_model(num_classes=3):
    torch.manual_seed(0)
    return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, num_classes))


def test_perfect_predictions():
    y = np.array([0, 1, 2, 2])
    m = compute_metrics(y, y, class_names=["a", "b", "c"])
    assert m["accuracy"] == 1.0 and m["macro_f1"] == 1.0
    assert m["confusion_matrix"] == [[1, 0, 0], [0, 1, 0], [0, 0, 2]]


def test_known_values_and_top2():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    y_score = np.array([[0.6, 0.3, 0.1],
                        [0.2, 0.7, 0.1],   # wrong at top-1, right at top-2
                        [0.1, 0.8, 0.1],
                        [0.1, 0.5, 0.4]])
    m = compute_metrics(y_true, y_pred, y_score, num_classes=3)
    assert m["accuracy"] == pytest.approx(0.75)
    # class 0 F1 = 2/3, class 1 F1 = 0.8, class 2 absent -> 0
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0.8 + 0) / 3)
    assert m["top2_accuracy"] == 1.0


def test_missing_class_keeps_full_confusion_matrix():
    m = compute_metrics([0, 0, 1], [0, 1, 1], class_names=["a", "b", "c", "d"])
    assert np.array(m["confusion_matrix"]).shape == (4, 4)
    assert set(m["per_class"]) >= {"a", "b", "c", "d"}


def test_svm_decision_scores_work_for_top2():
    y_true = np.array([0, 1, 2])
    scores = np.array([[-0.1, -0.9, -2.0], [-1.0, -0.2, -0.5], [-0.3, -1.5, -0.4]])
    m = compute_metrics(y_true, scores.argmax(1), scores, num_classes=3)
    assert m["accuracy"] == pytest.approx(2 / 3)
    assert m["top2_accuracy"] == 1.0


def test_predict_uint8_matches_normalised_float():
    """uint8 batches must be normalised exactly like fit() does, or scores silently drift."""
    torch.manual_seed(1)
    imgs = torch.randint(0, 256, (6, 3, 8, 8), dtype=torch.uint8)
    labels = torch.tensor([0, 1, 2, 0, 1, 2])
    normed = (imgs.float() / 255 - MEAN) / STD
    model = tiny_model()

    _, p_u8, s_u8 = predict(model, DataLoader(TensorDataset(imgs, labels), batch_size=4), CPU)
    y, p_f, s_f = predict(model, DataLoader(TensorDataset(normed, labels), batch_size=4), CPU)
    np.testing.assert_allclose(s_u8, s_f, atol=1e-5)
    assert (p_u8 == p_f).all() and (y == labels.numpy()).all()
    assert np.allclose(s_f.sum(axis=1), 1.0, atol=1e-5)


def test_save_metrics_handles_numpy(tmp_path):
    path = save_metrics({"accuracy": np.float32(0.5), "n": np.int64(3)}, "demo", tmp_path)
    data = json.loads(path.read_text())
    assert data == {"model": "demo", "accuracy": 0.5, "n": 3}


def test_count_params_and_timing():
    model = tiny_model()
    assert count_params(model) == 3 * 3 + 3
    assert measure_inference_ms(model, CPU, image_size=8, n_runs=5, warmup=1) > 0


def test_training_time_sums_stages(tmp_path):
    for i, secs in enumerate([[10, 20], [5]]):
        (tmp_path / f"h{i}.csv").write_text("epoch,epoch_time_sec\n" + "".join(f"{e},{s}\n" for e, s in enumerate(secs)))
    assert training_time_sec([tmp_path / "h0.csv", tmp_path / "h1.csv"]) == 35.0
