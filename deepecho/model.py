from __future__ import annotations

import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def build_model(num_classes: int, pretrained: bool = True):
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def load_checkpoint(checkpoint_path: str, device):
    import torch
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    classes = payload["classes"]
    model = build_model(len(classes), pretrained=False)
    model.load_state_dict(payload["model_state_dict"])
    model.to(device).eval()
    return model, classes, payload
