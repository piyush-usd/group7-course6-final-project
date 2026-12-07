"""Evaluation, metrics, explainability and report helpers (Engineer 3).

Grad-CAM lives in src.eval.gradcam and is imported on its own, since it needs
the optional grad-cam package.
"""
from src.eval.evaluate import (
    CHECKPOINTS,
    compute_metrics,
    count_params,
    evaluate_checkpoints,
    evaluate_model,
    evaluate_sklearn,
    get_device,
    load_checkpoint,
    measure_inference_ms,
    predict,
    save_metrics,
    save_predictions,
    training_time_sec,
)
from src.eval.error_analysis import most_confused_pairs, plot_misclassified_grid
from src.eval.report import build_report, load_all_metrics

__all__ = [
    "CHECKPOINTS",
    "build_report",
    "compute_metrics",
    "count_params",
    "evaluate_checkpoints",
    "evaluate_model",
    "evaluate_sklearn",
    "get_device",
    "load_all_metrics",
    "load_checkpoint",
    "measure_inference_ms",
    "most_confused_pairs",
    "plot_misclassified_grid",
    "predict",
    "save_metrics",
    "save_predictions",
    "training_time_sec",
]
