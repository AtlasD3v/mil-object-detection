import torch


def collate_fn_torchvision(batch):
    """
    torchvision detection models (Faster R-CNN, SSD, SSDLite, FCOS, RetinaNet)
    ждут List[Tensor] и List[Dict] - не стакаем в единый тензор.
    """
    images = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    return images, targets


def collate_fn_yolo(batch):
    """
    Используется только если YOLO тренируется через кастомный пайплайн
    (а не через ultralytics.YOLO.train, где collate не нужен вообще).
    """
    images = torch.stack([item[0] for item in batch], dim=0)

    all_boxes = []
    for i, (_, target) in enumerate(batch):
        boxes = target["boxes"]
        labels = target["labels"]

        if boxes.numel() == 0:
            continue

        img_idx_col = torch.full((boxes.shape[0], 1), i, dtype=torch.float32)
        labels_col = labels.unsqueeze(1).float()
        combined = torch.cat([img_idx_col, labels_col, boxes], dim=1)
        all_boxes.append(combined)

    if all_boxes:
        all_boxes = torch.cat(all_boxes, dim=0)
    else:
        all_boxes = torch.zeros((0, 6), dtype=torch.float32)

    return images, all_boxes
