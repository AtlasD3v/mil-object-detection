import torchvision
from torchvision.models import ResNet50_Weights


def build_model(num_classes, trainable_backbone_layers=3):
    """
    num_classes: реальные классы + 1 (background).
    trainable_backbone_layers: 0..5 для ResNet50.
    retinanet_resnet50_fpn_v2 использует Focal Loss внутри —
    помогает при дисбалансе классов (техника >> пехота).
    """
    model = torchvision.models.detection.retinanet_resnet50_fpn_v2(
        weights=None,
        weights_backbone=ResNet50_Weights.IMAGENET1K_V1,
        num_classes=num_classes,
        trainable_backbone_layers=trainable_backbone_layers,
    )
    return model


def print_trainable_summary(model):
    for name, param in model.named_parameters():
        print(f"{name:60s} requires_grad={param.requires_grad}")
