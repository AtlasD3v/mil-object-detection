

from ultralytics import YOLO

DATA_YAML = "D:/practicum/data/raw/final_dataset/dataset.yaml"
WEIGHTS_PATH = "checkpoints/yolo11/weights/best.pt"


def main():
    model = YOLO(WEIGHTS_PATH)

    results = model.val(data=DATA_YAML, split="val")

    print("\n=== Общие метрики ===")
    print(f"mAP@0.50:      {results.box.map50:.4f}")
    print(f"mAP@0.50:0.95: {results.box.map:.4f}")

    print("\n=== Per-class mAP@0.50:0.95 ===")
    class_names = results.names  # {0: "tank", 1: "human", ...}
    per_class_map = results.box.maps  # массив в том же порядке, что class_names

    for class_id, class_name in class_names.items():
        print(f"  {class_name} (id={class_id}): mAP={per_class_map[class_id]:.4f}")


if __name__ == "__main__":
    main()
