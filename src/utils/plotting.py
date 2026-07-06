"""
Вспомогательные функции визуализации для раздела «Результаты» отчёта:
графики loss-функции по эпохам, графики метрик (mAP) по эпохам,
сравнительные бар-чарты моделей.

Использование (после того как обучение уже даёт логи/историю):

    from src.utils.plotting import plot_loss_curve, plot_metric_comparison

    plot_loss_curve(history={"faster_rcnn": [...], "yolo": [...]},
                     save_path="results/plots/loss_curves.png")
"""

import os
import matplotlib.pyplot as plt


def plot_loss_curve(history, save_path="results/plots/loss_curves.png"):
    """
    history: dict {model_name: [loss_epoch_1, loss_epoch_2, ...]}
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    plt.figure(figsize=(8, 5))
    for model_name, losses in history.items():
        epochs = list(range(1, len(losses) + 1))
        plt.plot(epochs, losses, marker="o", label=model_name)

    plt.xlabel("Эпоха")
    plt.ylabel("Train loss")
    plt.title("Кривые обучения по моделям")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Сохранено: {save_path}")


def plot_metric_comparison(metrics_dict, metric_name="mAP@0.50:0.95",
                            save_path="results/plots/metric_comparison.png"):
    """
    metrics_dict: dict {model_name: значение_метрики}
    Строит горизонтальный бар-чарт сравнения моделей по одной метрике.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    models = list(metrics_dict.keys())
    values = list(metrics_dict.values())

    plt.figure(figsize=(8, 5))
    plt.barh(models, values, color="steelblue")
    plt.xlabel(metric_name)
    plt.title(f"Сравнение моделей по метрике {metric_name}")
    plt.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Сохранено: {save_path}")


def plot_per_class_metric(per_class_dict, model_name,
                           save_path=None):
    """
    per_class_dict: dict {class_name: mAP_значение} для одной модели.
    Отдельно важно для отслеживания качества по недопредставленному
    классу (пехота) на фоне превалирующего класса (техника).
    """
    if save_path is None:
        save_path = f"results/plots/{model_name}_per_class_map.png"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    classes = list(per_class_dict.keys())
    values = list(per_class_dict.values())

    plt.figure(figsize=(6, 4))
    plt.bar(classes, values, color=["indianred", "seagreen"])
    plt.ylabel("mAP@0.50:0.95")
    plt.title(f"{model_name}: per-class mAP")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Сохранено: {save_path}")
