"""Engineer 3: EfficientNet-B0 (and optional ViT-B/16) trained with the shared fit().

Same recipe as the ResNet-50 run so the comparison is fair: a short head-only
warm-up, then full fine-tuning with a lower backbone LR. Settings come from
configs/default.yaml (training.efficientnet_b0_stage1 / _stage2).
"""
from src.models.factory import build_model, set_backbone_trainable
from src.train.trainer import fit

STAGE_DEFAULTS = {
    "efficientnet_b0": (
        {"epochs": 2, "head_lr": 1e-3, "patience": 2},
        {"epochs": 10, "head_lr": 3e-4, "backbone_lr": 1e-4, "patience": 4},
    ),
    "vit_base_patch16_224": (
        {"epochs": 1, "head_lr": 5e-4, "patience": 1},
        {"epochs": 8, "head_lr": 5e-5, "backbone_lr": 5e-5, "patience": 3},
    ),
}
STAGE_KEYS = ("epochs", "head_lr", "backbone_lr", "lr", "patience",
              "label_smoothing", "weight_decay", "aug")


def _stage_cfg(defaults, overrides, name, results_dir, class_weights, seed):
    cfg = dict(defaults)
    cfg.update({k: v for k, v in (overrides or {}).items() if k in STAGE_KEYS})
    cfg.update({"name": name, "results_dir": str(results_dir),
                "class_weights": class_weights, "seed": seed})
    return cfg


def train_two_stage(model_name, train_dl, val_dl, num_classes, class_weights=None,
                    results_dir="results", cfg=None, seed=42, pretrained=True):
    """Stage 1: head only. Stage 2: full fine-tune. Returns (model, hist_stage1, hist_stage2).

    Checkpoints land in results/<model_name>_stage1/ and results/<model_name>_stage2/;
    stage 2's best.pt is the one to evaluate.
    """
    cfg = cfg or {}
    s1_default, s2_default = STAGE_DEFAULTS.get(model_name, STAGE_DEFAULTS["efficientnet_b0"])
    model = build_model(model_name, num_classes=num_classes, pretrained=pretrained)

    set_backbone_trainable(model, False)
    h1 = fit(model, train_dl, val_dl, _stage_cfg(
        {**s1_default, "backbone_lr": 0.0}, cfg.get(f"{model_name}_stage1"),
        f"{model_name}_stage1", results_dir, class_weights, seed))

    set_backbone_trainable(model, True)
    h2 = fit(model, train_dl, val_dl, _stage_cfg(
        s2_default, cfg.get(f"{model_name}_stage2"),
        f"{model_name}_stage2", results_dir, class_weights, seed))
    return model, h1, h2


def train_efficientnet_b0(train_dl, val_dl, num_classes, class_weights=None,
                          results_dir="results", cfg=None, seed=42, pretrained=True):
    return train_two_stage("efficientnet_b0", train_dl, val_dl, num_classes, class_weights,
                           results_dir, cfg, seed, pretrained)
