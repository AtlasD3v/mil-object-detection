"""

Использование:
    python main.py --model faster_rcnn --mode train
    python main.py --model yolo --mode eval
    python main.py --model all --mode train      # обучить все 5 моделей подряд
    python main.py --model all --mode eval       # оценить все 5 моделей подряд
"""

import argparse
import traceback

MODEL_CHOICES = ["faster_rcnn", "ssdlite", "fcos", "retinanet", "yolo", "all"]
MODE_CHOICES = ["train", "eval"]


def run_single(model_name, mode):
    print(f"\n{'=' * 60}")
    print(f"Запуск: model={model_name}, mode={mode}")
    print(f"{'=' * 60}")

    if mode == "train":
        if model_name == "faster_rcnn":
            from src.training.train_faster_rcnn import main as entry
        elif model_name == "ssdlite":
            from src.training.train_ssdlite import main as entry
        elif model_name == "fcos":
            from src.training.train_fcos import main as entry
        elif model_name == "retinanet":
            from src.training.train_retinanet import main as entry
        elif model_name == "yolo":
            from src.training.train_yolo import main as entry
        else:
            raise ValueError(f"Неизвестная модель: {model_name}")
    else:  # mode == "eval"
        if model_name == "faster_rcnn":
            from src.evaluation.eval_faster_rcnn import main as entry
        elif model_name == "ssdlite":
            from src.evaluation.eval_ssdlite import main as entry
        elif model_name == "fcos":
            from src.evaluation.eval_fcos import main as entry
        elif model_name == "retinanet":
            from src.evaluation.eval_retinanet import main as entry
        elif model_name == "yolo":
            from src.evaluation.eval_yolo import main as entry
        else:
            raise ValueError(f"Неизвестная модель: {model_name}")

    entry()


def main():
    parser = argparse.ArgumentParser(
        description="Единая точка входа: обучение/оценка любой из 5 моделей детекции."
    )
    parser.add_argument(
        "--model",
        choices=MODEL_CHOICES,
        required=True,
        help="Какую модель запускать. 'all' - последовательно все пять.",
    )
    parser.add_argument(
        "--mode",
        choices=MODE_CHOICES,
        default="train",
        help="train - обучение, eval - оценка на валидационном датасете.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="При --model all: не останавливаться, если одна из моделей упала с ошибкой.",
    )

    args = parser.parse_args()

    models_to_run = (
        ["faster_rcnn", "ssdlite", "fcos", "retinanet", "yolo"]
        if args.model == "all"
        else [args.model]
    )

    failed = []
    for model_name in models_to_run:
        try:
            run_single(model_name, args.mode)
        except Exception as e:
            print(f"[ОШИБКА] Модель '{model_name}' завершилась с исключением: {e}")
            traceback.print_exc()
            failed.append(model_name)
            if not args.continue_on_error:
                raise

    if failed:
        print(f"\nЗавершено с ошибками для моделей: {failed}")
    else:
        print(f"\nВсе запуски ({args.mode}) для {models_to_run} завершены успешно.")


if __name__ == "__main__":
    main()
