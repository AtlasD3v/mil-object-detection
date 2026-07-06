import torchvision
from torchvision.models import ResNet50_Weights


def build_model(num_classes, trainable_backbone_layers=3):
    """
    num_classes: реальные классы + 1 (background).
    trainable_backbone_layers: 0..5 для ResNet50.
        0 = только FPN+голова обучаемы, 5 = весь ResNet обучаем.
    """
    model = torchvision.models.detection.fcos_resnet50_fpn(
        weights=None,
        weights_backbone=ResNet50_Weights.IMAGENET1K_V1,
        num_classes=num_classes,
        trainable_backbone_layers=trainable_backbone_layers,
    )
    return model


def print_trainable_summary(model):
    for name, param in model.named_parameters():
        print(f"{name:60s} requires_grad={param.requires_grad}")
