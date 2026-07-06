import torchvision
from torchvision.models import MobileNet_V3_Large_Weights


def build_model(num_classes, trainable_backbone_layers=3):

    model = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(
        weights=None,
        weights_backbone=MobileNet_V3_Large_Weights.IMAGENET1K_V1,
        num_classes=num_classes,
        trainable_backbone_layers=trainable_backbone_layers,
    )
    return model


def print_trainable_summary(model):
    for name, param in model.named_parameters():
        print(f"{name:60s} requires_grad={param.requires_grad}")
