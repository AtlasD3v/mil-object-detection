import os
import configparser

import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2

cfg_path = "D:\\practicum\\configs\\config.ini"


class MyCustomDataset(Dataset):
    """
    split: "train" или "val" — определяет, из каких путей конфига читать данные
           и нужно ли применять аугментации (аугментации — только для train).
    model_type: "torchvision" — абсолютные координаты x_min,y_min,x_max,y_max
                "yolo"        — нормализованные cx,cy,w,h (используется редко,
                                т.к. YOLO обычно тренируется через ultralytics
                                напрямую по dataset.yaml, без этого класса)
    """

    def __init__(self, split="train", model_type="torchvision"):
        assert split in ("train", "val"), "split должен быть 'train' или 'val'"
        assert model_type in ("torchvision", "yolo"), "неизвестный model_type"

        self.config = configparser.ConfigParser()
        if os.path.exists(cfg_path):
            self.config.read(cfg_path, encoding='utf-8')

        self.split = split
        self.model_type = model_type

        img_key = f"{split}_images_path"
        lbl_key = f"{split}_labels_path"
        self.img_dir = self.config.get('dataset', img_key, fallback=None)
        self.labels_dir = self.config.get('dataset', lbl_key, fallback=None)

        if self.img_dir is None or not os.path.exists(self.img_dir):
            raise FileNotFoundError(
                f"Путь к изображениям для split='{split}' не найден в конфиге "
                f"(ключ '{img_key}' в секции [dataset])"
            )

        self.resolution_w = self.config.getint('images', 'resolution_w', fallback=640)
        self.resolution_h = self.config.getint('images', 'resolution_h', fallback=640)

        self.image_files = sorted([
            entry for entry in os.listdir(self.img_dir)
            if os.path.isfile(os.path.join(self.img_dir, entry))
        ])

        # Аугментации (флип, изменение яркости и т.д.) применяются ТОЛЬКО на train.
        # На val/test нужен чистый letterbox+normalize, без случайных искажений,
        # иначе метрики валидации будут "плавать" от запуска к запуску.
        augment = (split == "train")
        self.transform = self._build_transform(augment=augment)

    def __len__(self):
        return len(self.image_files)

    def _build_transform(self, augment):
        target_size = max(self.resolution_w, self.resolution_h)

        steps = []

        if augment:
            steps += [
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(p=0.3),
                A.HueSaturationValue(p=0.2),
            ]

        steps += [
            A.LongestMaxSize(max_size=target_size),
            A.PadIfNeeded(
                min_height=self.resolution_h,
                min_width=self.resolution_w,
                border_mode=cv2.BORDER_CONSTANT,
                value=(114, 114, 114),
            ),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]

        return A.Compose(
            steps,
            bbox_params=A.BboxParams(
                format='yolo',
                label_fields=['class_labels'],
                min_visibility=0.1,
            ),
        )

    def __getitem__(self, index):
        img_path = os.path.join(self.img_dir, self.image_files[index])

        image = self.read_image(img_path)
        boxes, classes = self.read_labels(img_path)

        transformed = self.transform(image=image, bboxes=boxes, class_labels=classes)

        image_tensor = transformed['image']
        boxes_yolo = transformed['bboxes']
        labels_out = transformed['class_labels']

        new_h, new_w = image_tensor.shape[1], image_tensor.shape[2]

        if self.model_type == "yolo":
            boxes_tensor = torch.as_tensor(boxes_yolo, dtype=torch.float32).reshape(-1, 4)
            labels_tensor = torch.as_tensor(labels_out, dtype=torch.int64)
            target = {"boxes": boxes_tensor, "labels": labels_tensor}
        else:
            boxes_abs = [self._yolo_to_pascal_voc(b, new_w, new_h) for b in boxes_yolo]
            boxes_tensor = torch.as_tensor(boxes_abs, dtype=torch.float32).reshape(-1, 4)
            labels_tensor = torch.as_tensor(labels_out, dtype=torch.int64)

            target = {
                "boxes": boxes_tensor,
                "labels": labels_tensor,
                "image_id": torch.tensor([index]),
            }

        return image_tensor, target

    def read_image(self, path):
        image = cv2.imread(path)
        if image is None:
            raise ValueError(f"Не удалось прочитать изображение: {path}")
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image_rgb

    def read_labels(self, img_path):
        file_name = os.path.splitext(os.path.basename(img_path))[0]
        labels_path = os.path.join(self.labels_dir, file_name + ".txt")

        boxes = []
        classes = []

        if not os.path.exists(labels_path):
            return boxes, classes

        with open(labels_path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue

                class_id = int(parts[0])
                bbox = list(map(float, parts[1:5]))
                classes.append(class_id)
                boxes.append(bbox)

        return boxes, classes

    @staticmethod
    def _yolo_to_pascal_voc(bbox, img_w, img_h):
        cx, cy, w, h = bbox
        x_min = (cx - w / 2) * img_w
        y_min = (cy - h / 2) * img_h
        x_max = (cx + w / 2) * img_w
        y_max = (cy + h / 2) * img_h
        return [x_min, y_min, x_max, y_max]
