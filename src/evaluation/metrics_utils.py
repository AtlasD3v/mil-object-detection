import torch
from torchmetrics.detection.mean_ap import MeanAveragePrecision


@torch.no_grad()
def evaluate_torchvision_model(model, val_loader, device, class_names=None):
    """
    class_names: dict {class_id: "название"}, БЕЗ учёта background (0),
                 т.е. например {1: "tank", 2: "human"} - так же, как
                 пронумерованы реальные классы в num_classes-1.

    Возвращает словарь с общей mAP и per-class mAP/mAR - это как раз
    и нужно, чтобы отслеживать, не "проседает" ли пехота на фоне техники
    из-за дисбаланса классов.
    """
    model.eval()
    model.to(device)

    metric = MeanAveragePrecision(
        box_format="xyxy",
        class_metrics=True,   # без этого per-class breakdown не считается
    )

    for images, targets in val_loader:
        images = [img.to(device) for img in images]

        predictions = model(images)

        preds_formatted = [
            {
                "boxes": p["boxes"].detach().cpu(),
                "scores": p["scores"].detach().cpu(),
                "labels": p["labels"].detach().cpu(),
            }
            for p in predictions
        ]

        targets_formatted = [
            {
                "boxes": t["boxes"].cpu(),
                "labels": t["labels"].cpu(),
            }
            for t in targets
        ]

        metric.update(preds_formatted, targets_formatted)

    result = metric.compute()

    print("\n=== Общие метрики ===")
    print(f"mAP (IoU 0.50:0.95): {result['map'].item():.4f}")
    print(f"mAP@0.50:           {result['map_50'].item():.4f}")
    print(f"mAP@0.75:           {result['map_75'].item():.4f}")
    print(f"mAR (max detections=100): {result['mar_100'].item():.4f}")

    if "map_per_class" in result and result["map_per_class"].numel() > 0:
        print("\n=== Per-class mAP (IoU 0.50:0.95) ===")
        per_class_map = result["map_per_class"]
        per_class_ids = result.get("classes", None)

        for i, class_id in enumerate(per_class_ids.tolist() if per_class_ids is not None else range(len(per_class_map))):
            name = class_names.get(class_id, f"class_{class_id}") if class_names else f"class_{class_id}"
            print(f"  {name} (id={class_id}): mAP={per_class_map[i].item():.4f}")

    return result
