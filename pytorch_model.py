import torch.nn as nn

from torchvision.models import MobileNet_V2_Weights, mobilenet_v2


def create_model(num_classes=11, dropout=0.3, freeze_backbone=True):
    model = mobilenet_v2(
        weights=MobileNet_V2_Weights.DEFAULT
    )

    if freeze_backbone:
        for parameter in model.features.parameters():
            parameter.requires_grad = False

    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(model.last_channel, num_classes)
    )

    return model