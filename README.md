# military-object-detection

Проект по учебной практике: сравнение 5 моделей детекции объектов
(военная техника + военная пехота) — Faster R-CNN, SSDLite, FCOS,
RetinaNet, YOLOv11.

## Структура проекта

```
cv-project-template/
    README.md
    requirements.txt
    setup.py
    .gitignore
    main.py                     # единая точка входа: python main.py --model ... --mode ...
    configs/
        default.yaml             # гиперпараметры экспериментов
    data/
        raw/                     # исходные объединённые датасеты (images/labels)
        processed/               # после дедупликации/аугментации, если сохраняете отдельно
    src/
        dataset/
            dataset.py            # MyCustomDataset (split="train"/"val", model_type="torchvision"/"yolo")
            collate.py             # collate_fn_torchvision, collate_fn_yolo
        models/
            faster_rcnn.py
            ssdlite.py
            fcos.py
            retinanet.py
            freeze_utils.py        # точечная заморозка слоёв по имени (опционально)
        training/
            train_common.py         # общий движок обучения для 4 torchvision-моделей
            train_faster_rcnn.py
            train_ssdlite.py
            train_fcos.py
            train_retinanet.py
            train_yolo.py            # отдельно, через ultralytics
        evaluation/
            metrics_utils.py         # per-class mAP через torchmetrics
            eval_faster_rcnn.py
            eval_ssdlite.py
            eval_fcos.py
            eval_retinanet.py
            eval_yolo.py              # отдельно, через model.val() ultralytics
        utils/
            plotting.py               # графики loss/метрик для раздела "Результаты" отчёта
    notebooks/
        exploration.ipynb             # анализ и визуализация датасета (создать по мере EDA)
    results/
        checkpoints/
        plots/
        logs/
```

## Установка

```bash
pip install -r requirements.txt --break-system-packages
```

## Запуск через main.py

```bash
python main.py --model faster_rcnn --mode train
python main.py --model yolo --mode eval
python main.py --model all --mode train --continue-on-error   # обучить все 5 моделей подряд
```

## Требуемый config.ini (для MyCustomDataset)

`src/dataset/dataset.py` ожидает секции `[dataset]` и `[images]` в
отдельном `config.ini` (путь задан в начале файла как `cfg_path`):

```ini
[dataset]
train_images_path = D:\practicum\data\raw\final_dataset\train\images
train_labels_path = D:\practicum\data\raw\final_dataset\train\labels
val_images_path   = D:\practicum\data\raw\final_dataset\valid\images
val_labels_path    = D:\practicum\data\raw\final_dataset\valid\labels

[images]
resolution_w = 640
resolution_h = 640
```

## Число классов (NUM_CLASSES)

Для torchvision-моделей (Faster R-CNN, SSDLite, FCOS, RetinaNet)
`NUM_CLASSES` включает background как класс 0. Если в `dataset.yaml`
`names: {0: tank, 1: human}` — используйте `NUM_CLASSES = 3` и
`CLASS_NAMES = {1: "tank", 2: "human"}` (сдвиг +1). Для YOLO сдвиг не нужен.

## Порядок работы

1. Настроить `config.ini` и `configs/default.yaml` под свои пути/классы.
2. Запустить нужный `python main.py --model <name> --mode train`.
3. Оценить: `python main.py --model <name> --mode eval` — получите
   общий mAP и per-class breakdown (важно для отслеживания дисбаланса
   классов техника/пехота).
4. Использовать `src/utils/plotting.py` для построения графиков в
   `results/plots/` — они пойдут в раздел «Результаты» отчёта.
