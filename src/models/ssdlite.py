import torchvision
from torchvision.models import MobileNet_V3_Large_Weights


def build_model(num_classes, trainable_backbone_layers=3):
    """
    num_classes: реальные классы + 1 (background).
    trainable_backbone_layers: 0..6, тот же backbone, что и Faster R-CNN.
    """
    model = torchvision.models.detection.ssdlite320_mobilenet_v3_large(
        weights=None,
        weights_backbone=MobileNet_V3_Large_Weights.IMAGENET1K_V1,
        num_classes=num_classes,
        trainable_backbone_layers=trainable_backbone_layers,
    )
    return model


def print_trainable_summary(model):
    for name, param in model.named_parameters():
        print(f"{name:60s} requires_grad={param.requires_grad}")
