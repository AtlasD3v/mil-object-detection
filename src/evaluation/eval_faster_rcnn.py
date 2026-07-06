import torch
from torch.utils.data import DataLoader

from src.dataset.dataset import MyCustomDataset
from src.dataset.collate import collate_fn_torchvision
from src.models.faster_rcnn import build_model
from src.evaluation.metrics_utils import evaluate_torchvision_model

NUM_CLASSES = 8
CHECKPOINT_PATH = "checkpoints/faster_rcnn/faster_rcnn_best.pth"
BATCH_SIZE = 4

# id соответствуют вашему итоговому dataset.yaml (0 = background, дальше реальные классы)
CLASS_NAMES = {0: "solider", 1: "tank", 2: "launcher_veh", 3: "arm_pers_veh", 4: "aircraft", 5: "car", 6: "radars"}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_dataset = MyCustomDataset(split="val", model_type="torchvision")
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn_torchvision,
        num_workers=4,
    )

    model = build_model(num_classes=NUM_CLASSES)

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Загружен чекпоинт: {CHECKPOINT_PATH} (эпоха {checkpoint['epoch']})")

    evaluate_torchvision_model(model, val_loader, device, class_names=CLASS_NAMES)


if __name__ == "__main__":
    main()
