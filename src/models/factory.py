"""Simple model factory and backbone/head helpers."""
import torch.nn as nn
from torchvision import models
from src.models.small_cnn import SmallCNN


def build_model(name, num_classes, pretrained=True):
    """Build SmallCNN, ResNet-50, EfficientNet-B0, or ViT-B/16."""
    key = name.strip().lower()
    if key == "small_cnn":
        return SmallCNN(num_classes=num_classes)

    try:
        import timm
        return timm.create_model(key, pretrained=pretrained, num_classes=num_classes)
    except ImportError:
        if key == "resnet50":
            m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
            m.fc = nn.Linear(m.fc.in_features, num_classes)
            return m
        if key == "efficientnet_b0":
            m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
            m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
            return m
        if key == "vit_base_patch16_224":
            m = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT if pretrained else None)
            m.heads.head = nn.Linear(m.heads.head.in_features, num_classes)
            return m
        raise ValueError(f"Unknown model: {name}")


def get_head(model):
    """Return the classifier head module."""
    if hasattr(model, "get_classifier"):
        return model.get_classifier()
    for attr in ("fc", "classifier", "head", "heads"):
        if isinstance(getattr(model, attr, None), nn.Module):
            return getattr(model, attr)
    raise ValueError(f"No classifier head found on {type(model).__name__}")


def set_backbone_trainable(model, trainable=True):
    """Freeze or unfreeze backbone layers while keeping the head trainable."""
    head_ids = {id(p) for p in get_head(model).parameters()}
    for p in model.parameters():
        p.requires_grad = True if id(p) in head_ids else trainable
