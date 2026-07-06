import os
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import configparser

cfg_path = "D:\\practicum\\configs\\config.ini"

class MyCustomDataset(Dataset):
    def __init__(self, model_type="torchvision"):
        self.config = configparser.ConfigParser()
        if os.path.exists(cfg_path):
            self.config.read(cfg_path, encoding='utf-8')

        self.model_type = model_type
        self.img_dir = self.config.get('dataset', 'train_images_path', fallback='Данные отсутствуют')
        self.labels_dir = self.config.get('dataset', 'train_labels_path', fallback='информация о лейблах отсутствует')

        # Целевое разрешение (для квадратного letterbox-ресайза)
        self.resolution_w = self.config.getint('images', 'resolution_w', fallback=640)
        self.resolution_h = self.config.getint('images', 'resolution_h', fallback=640)

        # Список файлов кэшируем один раз, а не пересчитываем на каждый __len__/__getitem__
        self.image_files = sorted([
            entry for entry in os.listdir(self.img_dir)
            if os.path.isfile(os.path.join(self.img_dir, entry))
        ])

        self.transform = self._build_transform()

    def __len__(self):
        return len(self.image_files)

    def _build_transform(self):
        # LongestMaxSize + PadIfNeeded = letterbox: пропорциональный ресайз без искажения
        # + добивание полями до квадрата, без потери информации 
        target_size = max(self.resolution_w, self.resolution_h)

        return A.Compose(
            [
                A.LongestMaxSize(max_size=target_size),
                A.PadIfNeeded(
                    min_height=self.resolution_h,
                    min_width=self.resolution_w,
                    border_mode=cv2.BORDER_CONSTANT,
                    value=(114, 114, 114),
                ),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ],
            bbox_params=A.BboxParams(
                format='yolo',              # исходные координаты в датасете хранятся так
                label_fields=['class_labels'],
                min_visibility=0.0,          # при паддинге/кропе объект может частично обрезаться
            ),
        )

    def __getitem__(self, index):
        img_path = os.path.join(self.img_dir, self.image_files[index])

        image = self.read_image(img_path)                 # чтение и перевод в RGB, HWC, uint8
        boxes, classes = self.read_labels(img_path)        # нормализованные yolo-боксы + классы

        # Albumentations сам пересчитает координаты боксов под новый размер картинки
        transformed = self.transform(image=image, bboxes=boxes, class_labels=classes)

        image_tensor = transformed['image']            # уже нормализованный CHW-тензор
        boxes_yolo = transformed['bboxes']              # всё ещё нормализованные cx,cy,w,h,
                                                         # но относительно НОВОГО (letterbox) изображения
        labels_out = transformed['class_labels']

        new_h, new_w = image_tensor.shape[1], image_tensor.shape[2]

        if self.model_type == "yolo":
            # YOLO сам ожидает нормализованные cx,cy,w,h - конвертация не нужна
            boxes_tensor = torch.as_tensor(boxes_yolo, dtype=torch.float32).reshape(-1, 4)
            labels_tensor = torch.as_tensor(labels_out, dtype=torch.int64)
            target = {"boxes": boxes_tensor, "labels": labels_tensor}
        else:
            # Faster R-CNN / SSD / большинство torchvision-моделей ждут
            # абсолютные пиксельные координаты в формате x_min, y_min, x_max, y_max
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
                bbox = list(map(float, parts[1:5]))  # cx, cy, w, h - нормализованные [0,1]
                classes.append(class_id)
                boxes.append(bbox)

        return boxes, classes

    @staticmethod
    def _yolo_to_pascal_voc(bbox, img_w, img_h):
        """
        Конвертирует нормализованный yolo-формат (cx, cy, w, h)
        в абсолютные пиксельные координаты (x_min, y_min, x_max, y_max),
        которые ожидают torchvision-детекторы (Faster R-CNN, SSD, RetinaNet и т.д.)
        """
        cx, cy, w, h = bbox
        x_min = (cx - w / 2) * img_w
        y_min = (cy - h / 2) * img_h
        x_max = (cx + w / 2) * img_w
        y_max = (cy + h / 2) * img_h
        return [x_min, y_min, x_max, y_max]