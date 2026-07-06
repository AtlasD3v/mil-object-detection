from src.models.retinanet import build_model, print_trainable_summary
from src.training.train_common import run_training

NUM_CLASSES = 8
TRAINABLE_BACKBONE_LAYERS = 3   # 0..5 для ResNet50

BATCH_SIZE = 4
NUM_EPOCHS = 20
LEARNING_RATE = 0.005
CHECKPOINT_DIR = "checkpoints/retinanet"


def main():
    model = build_model(
        num_classes=NUM_CLASSES,
        trainable_backbone_layers=TRAINABLE_BACKBONE_LAYERS,
    )

    print("Сводка по заморозке слоёв ДО обучения:")
    print_trainable_summary(model)

    run_training(
        model=model,
        model_name="retinanet",
        num_epochs=NUM_EPOCHS,
        batch_size=BATCH_SIZE,
        lr=LEARNING_RATE,
        checkpoint_dir=CHECKPOINT_DIR,
    )


if __name__ == "__main__":
    main()
