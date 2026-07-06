

from ultralytics import YOLO

DATA_YAML = "D:/practicum/data/raw/final_dataset/dataset.yaml"
PRETRAINED_WEIGHTS = "yolo11n.pt"   # можно заменить на yolo11s.pt/yolo11m.pt и т.д.

IMG_SIZE = 640
BATCH_SIZE = 16
NUM_EPOCHS = 50
FREEZE_LAYERS = 10   # сколько первых слоёв заморозить (аналог trainable_backbone_layers)


def main():
    model = YOLO(PRETRAINED_WEIGHTS)

    model.train(
        data=DATA_YAML,
        epochs=NUM_EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        freeze=FREEZE_LAYERS,
        project="checkpoints",
        name="yolo11",
        exist_ok=True,
        cls=0.5,   
        copy_paste=0.1,
    )


if __name__ == "__main__":
    main()
